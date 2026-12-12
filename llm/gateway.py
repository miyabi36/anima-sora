"""Front door for the chat model: starts llama-server when the page is open, stops it when nobody is.

Listens on 127.0.0.1 only (the relay server does the login check). Writes nothing about requests.
"""
import http.client, http.server, json, os, pathlib, shlex, signal, subprocess, sys, threading, time

ROOT = pathlib.Path(__file__).resolve().parent
PORT = int(os.environ.get('GATE_PORT', 8090))
MODEL_PORT = int(os.environ.get('MODEL_PORT', 8092))
IDLE = int(os.environ.get('IDLE_SECONDS', 300))
NEED_MIB = 30000

lock = threading.Lock()
proc = None
seen = time.monotonic()
active = 0
error = ''


def command():
    if os.environ.get('MODEL_CMD'):          # used by the local test
        return shlex.split(os.environ['MODEL_CMD']), dict(os.environ)
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout
    free, gpu = max((int(m), i) for i, m in (line.split(', ') for line in out.split('\n') if line))
    if free < NEED_MIB:
        raise RuntimeError(f'GPU 메모리가 부족합니다 (가장 여유 있는 GPU가 {free // 1024}GB). 잠시 뒤 다시 시도하세요.')
    bins = ROOT / 'bin' / 'llama-b13171'
    libs = [str(bins)] + [str(p.parent) for p in (ROOT / 'bin').rglob('libcudart.so*')][:1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, LD_LIBRARY_PATH=':'.join(libs))
    return [str(bins / 'llama-server'),
            '-m', str(ROOT / 'models' / 'gemma-4-26b-a4b-heretic-trial-232-Q6_K.gguf'),
            '--mmproj', str(ROOT / 'models' / 'mmproj-gemma-4-26b-a4b-heretic-trial-232-bf16.gguf'),
            '-ngl', '999', '-c', '32768', '--parallel', '1',
            '--host', '127.0.0.1', '--port', str(MODEL_PORT),
            '--no-slots', '--log-disable', '--cache-ram', '0'], env


def ready():
    try:
        c = http.client.HTTPConnection('127.0.0.1', MODEL_PORT, timeout=2)
        c.request('GET', '/health')
        return c.getresponse().status == 200
    except OSError:
        return False


def state():
    if proc and proc.poll() is None:
        return 'on' if ready() else 'starting'
    return 'error' if error else 'off'


def start():
    global proc, error
    with lock:
        if proc and proc.poll() is None:
            return
        try:
            args, env = command()
            # Model output is discarded so no request data reaches disk.
            proc = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            error = ''
        except Exception as e:
            proc, error = None, str(e)


def stop():
    global proc
    with lock:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
        proc = None


def reaper():
    while True:
        time.sleep(min(10, IDLE / 4))
        if proc and not active and time.monotonic() - seen > IDLE:
            stop()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, kind='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/status':           # monitoring only: does not count as a visitor
            return self.reply(200, {'state': state()})
        if self.path.split('?')[0] in ('/', '/index.html'):
            return self.reply(200, (ROOT / 'web' / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        self.reply(404, {})

    def do_POST(self):
        global seen, active
        seen = time.monotonic()
        body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
        if self.path == '/ping':             # sent by every open page
            start()
            return self.reply(200, {'state': state(), 'error': error})
        if self.path == '/extract':          # PDF bytes in, text out, through pipes only (nothing saved)
            r = subprocess.run(['pdftotext', '-layout', '-', '-'], input=body, capture_output=True, timeout=60)
            if r.returncode:
                return self.reply(400, {})
            return self.reply(200, {'text': r.stdout.decode('utf-8', 'replace')})
        if self.path != '/v1/chat/completions':
            return self.reply(404, {})
        start()
        if state() != 'on':
            return self.reply(503, {'state': state(), 'error': error})
        with lock:
            active += 1
        upstream = http.client.HTTPConnection('127.0.0.1', MODEL_PORT, timeout=600)
        try:
            upstream.request('POST', self.path, body, {'Content-Type': 'application/json'})
            res = upstream.getresponse()
            self.send_response(res.status)
            self.send_header('Content-Type', res.headers.get('Content-Type', 'application/json'))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            while chunk := res.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError:
            pass                             # visitor pressed stop or left; closing upstream cancels generation
        finally:
            upstream.close()
            with lock:
                active -= 1
            seen = time.monotonic()


def main():
    server = http.server.ThreadingHTTPServer(('127.0.0.1', PORT), Handler)

    def quit(*_):
        stop()
        sys.exit(0)
    signal.signal(signal.SIGTERM, quit)
    threading.Thread(target=reaper, daemon=True).start()
    server.serve_forever()


if __name__ == '__main__':
    main()

"""Web search by reading DuckDuckGo's plain result page. Keeps and logs nothing."""
import concurrent.futures, html.parser, http.client, ipaddress, re, urllib.parse, urllib.request

AGENT = 'Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0'
PAGES, PAGE_CHARS, RESULTS, MAX_BYTES = 3, 2500, 5, 1_000_000


def _public(conn):
    """Result links are untrusted: never talk to this machine or the school network."""
    if not ipaddress.ip_address(conn.sock.getpeername()[0]).is_global:
        conn.close()
        raise OSError('not a public address')


class _HTTP(http.client.HTTPConnection):
    def connect(self):
        super().connect()
        _public(self)


class _HTTPS(http.client.HTTPSConnection):
    def connect(self):
        super().connect()
        _public(self)


class _H(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_HTTP, req)


class _S(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_HTTPS, req, context=self._context)


# built by hand: no proxy, file:, ftp: or data: handlers
_opener = urllib.request.OpenerDirector()
for h in (_H(), _S(), urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPRedirectHandler(),
          urllib.request.HTTPErrorProcessor()):
    _opener.add_handler(h)


def fetch(url, data=None, timeout=8):
    req = urllib.request.Request(url, data=data, headers={'User-Agent': AGENT, 'Accept-Language': 'ko,en;q=0.8'})
    with _opener.open(req, timeout=timeout) as res:
        kind = res.headers.get_content_type()
        if res.status != 200 or kind not in ('text/html', 'text/plain', 'application/xhtml+xml'):
            raise OSError(f'{res.status} {kind}')
        raw = res.read(MAX_BYTES)
        charset = res.headers.get_content_charset()
    if not charset:
        m = re.search(rb'charset=["\']?([\w-]+)', raw[:4000])
        charset = m[1].decode() if m else 'utf-8'
    try:
        return raw.decode(charset, 'replace')
    except LookupError:
        return raw.decode('utf-8', 'replace')


class _Results(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.items, self.field, self.tag = [], None, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = (a.get('class') or '').split()
        if tag == 'a' and 'result__a' in cls:
            url = a.get('href') or ''
            q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            url = q.get('uddg', [url])[0]
            self.items.append({'title': '', 'url': url, 'snippet': ''})
            self.field, self.tag = 'title', tag
        elif 'result__snippet' in cls and self.items:
            self.field, self.tag = 'snippet', tag

    def handle_endtag(self, tag):
        if tag == self.tag:
            self.field = None

    def handle_data(self, data):
        if self.field:
            self.items[-1][self.field] += data


class _Text(html.parser.HTMLParser):
    SKIP = {'script', 'style', 'noscript', 'nav', 'header', 'footer', 'aside', 'form', 'svg', 'template'}

    def __init__(self):
        super().__init__()
        self.out, self.depth = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        elif tag in ('p', 'br', 'li', 'div', 'tr', 'h1', 'h2', 'h3'):
            self.out.append('\n')

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth:
            self.out.append(data)


def page_text(url):
    try:
        p = _Text()
        p.feed(fetch(url, timeout=6))
        lines = (' '.join(line.split()) for line in ''.join(p.out).split('\n'))
        return '\n'.join(line for line in lines if len(line) > 20)[:PAGE_CHARS]
    except Exception:
        return ''


def search(query):
    p = _Results()
    p.feed(fetch('https://html.duckduckgo.com/html/', urllib.parse.urlencode({'q': query[:300], 'kl': 'kr-kr'}).encode()))
    found = [r for r in p.items
             if r['url'].startswith(('http://', 'https://')) and 'duckduckgo.com/y.js' not in r['url']][:RESULTS]
    with concurrent.futures.ThreadPoolExecutor(PAGES) as pool:
        for r, text in zip(found, pool.map(page_text, [r['url'] for r in found[:PAGES]])):
            r['text'] = text
    return [{'title': ' '.join(r['title'].split()), 'url': r['url'], 'snippet': ' '.join(r['snippet'].split()),
             'text': r.get('text', '')} for r in found]

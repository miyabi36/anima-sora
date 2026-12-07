# Anima Sora (ComfyUI-AnimaMobileUI)

ComfyUI 커스텀 노드. 폰/아이패드용 UI(`/ipad`, `/mobile`).

## 앱 안에서 업데이트
설정 탭 → "앱 업데이트 (GitHub)" → 업데이트 확인 → 업데이트 적용.
이 레포의 코드 파일만 교체합니다. `user_presets.json`(내 프리셋), `default_presets.json`,
`random_artists.txt`, 태그 사전, 드라이브 로그인 정보는 건드리지 않습니다.

- 서버 코드(`.py`)가 바뀌면 ComfyUI가 자동으로 재시작됩니다. 화면(`index.html`)만 바뀌면 새로고침만 합니다.
- 문법 오류가 있는 코드는 적용하지 않고, 직전 버전으로 되돌리기도 가능합니다.
- 다른 레포/브랜치를 쓰려면 환경변수 `ANIMA_UPDATE_REPO`, `ANIMA_UPDATE_BRANCH`.

## 이 레포에 넣지 않는 것
토큰/비밀키(rclone, Google OAuth), 개인 프리셋, 와일드카드, 작가 목록. 최초 설치는 `Aaa.sh`가 담당합니다.

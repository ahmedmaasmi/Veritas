# Veritas web

Next.js (App Router, TypeScript, Tailwind) front end for the Veritas API.

```bash
npm ci
npm run dev        # http://localhost:3000, proxies /api/* to API_URL (default http://localhost:8000)
```

`app/api/[...path]/route.ts` forwards an allowlist of paths to the FastAPI service and reads `API_URL` at request time, so one image works locally and in Docker Compose.

---
name: Preview port diagnosis
description: Evidence and limits of diagnosing intermittent explicit-port Preview addresses
---

Do not treat an external Preview URL containing `:5000` as evidence of an application redirect.

**Why:** On 2026-11-12 the no-port development address returned the app normally, while the explicit-port address returned a Replit proxy 502 with `replit-proxy-error: repl unreachable`. The proxy error page retries its existing URL. The exact action that initially inserted the port was not established.

**How to apply:** Compare both addresses and inspect redirect headers before changing application code. Do not claim the intermittent trigger is proven or that restarting fixes Preview routing. Stopping the server also interrupts the user's external browser and background analysis.

# Security policy

The maintainer reviews private GitHub security reports for `preview-v0.2.2` for 90 days from its publication date. There is no guaranteed response time or fix. Support for `preview-v0.1` continues.

## Local access

`serve` accepts text on loopback. Any local process with access to the port can submit work by default. Set `HORIZON_API_KEY` before launch to require a matching bearer token on `/v1/*`. Use a unique local value with at least 16 printable ASCII characters and no spaces. The health route remains open and exposes session and queue status. Requests use local HTTP. Do not forward the port, expose it through a proxy or tunnel, or use a real cloud credential. The optional comparison server also listens on loopback.

The client resends history with each request. Protect client transcripts and diagnostic files. A failure writing required telemetry retires the session. Stop the process, fix the log destination and restart. See [the server guide](docs/SERVER.md) for request limits, cancellation and error handling.

## Reporting a vulnerability

Use **Report a vulnerability** in this repository's [Security tab](https://github.com/guilhermecrlucas/horizon-runmap-gemma4/security/advisories/new) to send a private report. Never post vulnerability details in a public issue.

Include the affected version or commit, Windows and driver versions, steps to reproduce, expected and observed behavior, and potential impact. Remove secrets, personal paths and private prompts from any logs you attach.

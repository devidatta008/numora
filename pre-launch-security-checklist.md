# Pre-Launch Security Checklist for AI-Built Apps

A step-by-step hardening guide to run against any AI-assisted ("vibe-coded") web app before it goes live — a portfolio project, a SaaS MVP, or an internal admin panel. It combines the original 6-check list with 8 additional checks that current research flags as the most common causes of real 2026 breaches in AI-generated codebases.

## How to use this file

1. Work through the steps **in order** — later checks assume earlier ones (auth, access control) are already in place.
2. Copy **one prompt at a time** into your AI coding assistant (Claude Code, Cursor, etc.). Don't paste all of them at once.
3. After each prompt runs, **read the diff yourself** before accepting it. AI-generated fixes still need human review — that's the whole point of this checklist.
4. Test the change (locally or in staging), commit, then move to the next step.
5. If a prompt flags something that was already fine, that's a good sign — move on.
6. Re-run this whole checklist any time you add a major feature (payments, file uploads, a new integration).

---

## PART 1 — Original Checklist (6 checks)

### Step 1 — Secure Authentication
**Why it matters:** Weak authentication is the easiest path to a full account takeover.
**Covers:** password hashing, session expiry, email verification, rate limiting, token security

```
Act as a senior security engineer. Review the authentication system of this
project and make it secure. Ensure passwords are securely hashed, sessions
expire, email verification is enabled, password reset tokens expire, login
attempts are rate limited, and authentication secrets are never exposed to
the frontend. Refactor any insecure authentication logic.
```

### Step 2 — Prevent Unauthorized Data Access
**Why it matters:** IDOR (Insecure Direct Object Reference) is one of the most common and dangerous vulnerabilities — it lets one user read or edit another user's data just by changing an ID in a request.
**Covers:** ownership checks, API authorization, DB queries, access control

```
Review all API endpoints and database queries. Ensure every request verifies
the logged-in user owns the data being accessed. Prevent insecure direct
object reference (IDOR) vulnerabilities by enforcing ownership checks before
reading, modifying, or deleting any resource.
```

### Step 3 — Secure Deployment & Monitoring
**Why it matters:** Apps are most vulnerable right after they go live in production — you need visibility and real protection, not just working code.
**Covers:** HTTPS enforced, secrets secured, DB not public, logging enabled, traffic detection

```
Configure the application for secure deployment. Enforce HTTPS, ensure
secrets are stored securely, restrict direct database access from the
public internet, and add logging for authentication attempts, API errors,
and unusual traffic patterns so suspicious behavior can be detected.
```

### Step 4 — Prevent Abuse & Bot Attacks
**Why it matters:** Bots can spam your app, scrape your data, inflate your API costs, and crash your system.
**Covers:** rate limiting, API abuse, login spam, automated requests

```
Add abuse protection to the application. Implement rate limiting for login
attempts, API endpoints, account creation, and AI generation requests.
Prevent bots or automated scripts from repeatedly calling endpoints or
scraping data.
```

### Step 5 — Protect Secrets & API Keys
**Why it matters:** Exposed API keys mean an instant breach. Frontend code should never hold secrets.
**Covers:** no keys in frontend, no secrets in repo, env variables, server-side only

```
Scan the entire project for secrets and credentials. Ensure API keys,
database service keys, and tokens are never exposed in frontend code or
committed to the repository. Move all secrets to secure environment
variables and ensure they are only used on the server.
```

### Step 6 — Validate & Sanitize User Input
**Why it matters:** User input is the biggest attack surface in any application. Treat all input as hostile.
**Covers:** SQL injection, XSS, command injection, file uploads, strict validation

```
Identify every place where user input enters the system including forms,
APIs, uploads, and query parameters. Add strict validation and sanitization
to prevent SQL injection, command injection, script injection, and unsafe
file uploads. Reject invalid data and enforce strict input types.
```

---

## PART 2 — Additional Checks (based on 2026 threat research)

The 2025 OWASP Top 10 re-ranked **Security Misconfiguration** to #2, folded **SSRF into Broken Access Control**, and added two new categories: **Software Supply Chain Failures** and **Mishandling of Exceptional Conditions**. Separately, industry tracking through 2026 (Georgia Tech's "Vibe Security Radar," OX Security, Cloud Security Alliance) found that a large share of AI-generated code ships with missing CORS/security-header configuration, hallucinated or malicious dependencies, and disabled database-level access controls — issues the original 6-check list doesn't fully cover. The steps below close those gaps.

### Step 7 — Harden CORS & Security Headers
**Why it matters:** Overly permissive CORS (e.g., wildcard origins combined with credentials) and missing security headers are exactly the kind of thing an AI assistant ships by default when no one reviews the output — and they're a direct path to cross-origin data theft and clickjacking.
**Covers:** CORS allow-list, CSP, HSTS, X-Content-Type-Options, X-Frame-Options, Referrer-Policy

```
Review the CORS configuration and HTTP response headers across this
application. Restrict CORS to an explicit allow-list of origins that
actually need access — never combine a wildcard origin with credentialed
requests. Add and correctly configure security headers: Content-Security-
Policy, Strict-Transport-Security, X-Content-Type-Options, X-Frame-Options
(or frame-ancestors), and Referrer-Policy. Remove any response headers that
leak server, framework, or library version information.
```

### Step 8 — Add CSRF Protection
**Why it matters:** If the app uses cookie-based sessions, any state-changing request (change email, transfer funds, delete account) can potentially be forged by a malicious site the user visits while logged in — unless CSRF defenses are in place.
**Covers:** anti-CSRF tokens, double-submit cookie pattern, SameSite cookies

```
Review every state-changing endpoint (POST, PUT, PATCH, DELETE) that relies
on cookie-based sessions. Add CSRF protection using anti-CSRF tokens or the
double-submit cookie pattern, and set session cookies with SameSite=Lax or
SameSite=Strict wherever possible. Confirm state-changing actions cannot be
triggered by a request originating from a third-party site.
```

### Step 9 — Secure the Software Supply Chain
**Why it matters:** AI coding assistants sometimes reference dependencies that don't actually exist on the registry (a technique attackers exploit by "slopsquatting" those exact names), and unpinned or unreviewed lockfiles have been the entry point for real 2025–2026 worm and credential-theft attacks against widely-used packages.
**Covers:** lockfile integrity, dependency existence, vulnerability scanning, script auditing

```
Audit the project's dependency manifest and lockfile. Confirm every listed
dependency actually exists on the official package registry under that
exact name (flag anything that looks hallucinated or typosquatted). Ensure
the lockfile is committed and installs are reproducible (e.g., npm ci /
pip install --require-hashes). Add automated dependency vulnerability
scanning to the build process, and flag any dependency with a known
critical CVE or with lifecycle/install scripts that aren't reviewed.
```

### Step 10 — Prevent Business Logic & Privilege Abuse
**Why it matters:** This goes a step beyond IDOR — it's about whether the *server* actually enforces the rules, not just whether users can see each other's data. AI-generated CRUD apps commonly trust client-sent values for price, quantity, or role, and leave admin routes reachable by anyone who guesses the URL.
**Covers:** server-side validation of pricing/quantity/roles, hidden admin route exposure

```
Review all business-critical workflows: checkout/pricing, quantity or
discount handling, and any role or permission changes. Ensure every one of
these is validated and authorized entirely server-side — never trust a
price, quantity, discount, or role value sent from the client. Confirm that
any admin or internal-only routes require proper authentication and role
checks, and are not reachable just because their URL isn't publicly linked.
```

### Step 11 — Secure AI/LLM API Integrations
**Why it matters:** If this project calls an LLM API (chat features, content generation, an AI marketing/automation layer, etc.), prompt injection is currently ranked the #1 risk in the OWASP Top 10 for LLM Applications — untrusted content can hijack the model into leaking data or triggering actions it shouldn't.
**Covers:** trusted vs. untrusted content separation, least-privilege tool access, human approval for sensitive actions

```
Review every place this application sends data to or receives data from an
LLM API. Clearly separate trusted system instructions from untrusted user
input or external content (documents, scraped pages, third-party data) in
every prompt sent to the model. Never let the model directly trigger
sensitive actions — sending emails, deleting records, making purchases,
changing account settings — without a deterministic, code-level check, and
require human approval for high-impact actions. Give the AI integration
only the minimum API scope and permissions it needs, and confirm the raw
API key is never exposed to client-side code.
```

### Step 12 — Handle Errors & Exceptions Safely
**Why it matters:** This is a newly-added OWASP category for 2025 — "Mishandling of Exceptional Conditions." Unhandled errors that leak stack traces, file paths, or query details give attackers a map of the system, and unsafe fallback behavior (failing "open" instead of "closed") can silently bypass validation or auth.
**Covers:** production error messages, safe fallback behavior for failed external calls

```
Review error handling across the application. Ensure unhandled exceptions
never leak stack traces, internal file paths, database queries, or
environment details to the client in production — return generic error
messages instead, with details only in server-side logs. Add safe fallback
behavior for failed external calls (payment processor, AI API, email
service) so that failures fail closed — never silently grant access, skip
validation, or complete an action when a dependency fails.
```

### Step 13 — Enforce Least-Privilege on Database & Infra Access
**Why it matters:** A disabled or missing Row-Level Security policy, or an app connecting with an overly-privileged database user, is one of the most common single causes of real data-exposure breaches in AI-built apps this year — the database ends up readable by anyone even though the frontend "looks" secure.
**Covers:** database user permissions, row-level security, public database exposure

```
Review database access configuration. Confirm the application connects
with a database user that has only the minimum permissions it needs — no
superuser or admin-level database credentials embedded in the app. If the
platform supports row-level security (e.g., Postgres/Supabase), confirm it
is enabled and that policies restrict each user to their own rows. Confirm
the database itself is not directly reachable from the public internet.
```

### Step 14 — Secure File Uploads & Storage
**Why it matters:** Unrestricted file uploads and publicly-readable storage buckets are a fast path to remote code execution or a full data leak, and are easy to miss because the upload "works" in testing.
**Covers:** file type/size restriction, content validation, private storage, signed URLs

```
Review file upload and storage handling. Restrict allowed file types and
sizes, validate actual file contents rather than trusting the file
extension, store uploaded files outside the web root or in a private cloud
storage bucket, and serve them only through authenticated, time-limited
signed URLs rather than permanent public links.
```

---

## Final Pre-Launch Checklist — Verify All 14

| # | Check | Status |
|---|-------|--------|
| 1 | Auth is secure | ☐ |
| 2 | No unauthorized data access (IDOR) | ☐ |
| 3 | Deployment is locked down | ☐ |
| 4 | Bots/abuse are controlled | ☐ |
| 5 | Secrets are protected | ☐ |
| 6 | All inputs validated | ☐ |
| 7 | CORS & security headers hardened | ☐ |
| 8 | CSRF protection in place | ☐ |
| 9 | Supply chain / dependencies audited | ☐ |
| 10 | Business logic enforced server-side | ☐ |
| 11 | AI/LLM integration secured | ☐ |
| 12 | Errors handled safely | ☐ |
| 13 | Database access least-privilege | ☐ |
| 14 | File uploads & storage secured | ☐ |

---

## A few things to keep in mind

- **Don't blindly accept AI fixes.** Read every diff. AI assistants — including the ones used to *fix* these issues — can introduce new bugs while patching old ones.
- **Rotate anything that was ever exposed.** If a key, token, or secret was ever committed to the repo or shipped to the frontend — even briefly — treat it as compromised and rotate it, don't just remove it.
- **Test in staging first**, especially for Steps 1, 2, 9, and 13 — these can break legitimate functionality if the AI over-corrects (e.g., locking out valid sessions, blocking a real dependency, enabling RLS without the right policies).
- **This is a checklist, not a guarantee.** For anything handling real user data or payments, a manual review or a professional security audit is still worth doing before a public launch.

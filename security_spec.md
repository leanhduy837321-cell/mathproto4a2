# Security Specification - MATHMASTER AI

## 1. Data Invariants
1. A student profile at `/users/{userId}` can only be created with `role == "student"` (unless created by a verified Admin), and `uid` must match `request.auth.uid`.
2. Non-admin users cannot escalate their `role` field or create records in `/admins/{adminId}`.
3. All user subcollections (`practiceAttempts`, `chatSessions`, `messages`, `studyGoals`) require the parent user document to exist and `userId == request.auth.uid`.
4. Only verified users (`request.auth.token.email_verified == true`) may write user data; curriculum collections (`lessons`, `questions`, `models3d`, `aiConfigs`) are writable exclusively by verified Admins.
5. All string fields enforce explicit `size()` limits, all arrays enforce bounded `size()`, and all timestamps validate `request.time`.

## 2. The "Dirty Dozen" Attack Payloads
1. **Self-Role Escalation**: `{ "uid": "u1", "role": "admin", ... }` -> DENIED on `/users/u1` create/update.
2. **Shadow Ghost Field**: `{ "uid": "u1", "role": "student", "isAdminOverride": true, ... }` -> DENIED by `keys().hasOnly(...)`.
3. **Unverified Email Spoofing**: Request with `email: "phanngocthuytran21022009@gmail.com"`, `email_verified: false` -> DENIED.
4. **Cross-User PII Read**: Authenticated student `u2` reading `/users/u1` -> DENIED.
5. **Blanket Users List Scrape**: Authenticated student `u2` listing `/users` -> DENIED.
6. **ID Poisoning**: Document ID of 500 characters or invalid chars `../admin` -> DENIED by `isValidId()`.
7. **Orphaned Attempt Write**: Creating `/users/u1/practiceAttempts/a1` when `/users/u1` does not exist -> DENIED by `exists(...)`.
8. **Cross-Owner Spoof in Subcollection**: `u2` creating `/users/u1/chatSessions/s1` with `userId: "u1"` -> DENIED by `isOwner(userId)` + `userId == request.auth.uid`.
9. **Oversized Payload (Denial of Wallet)**: Creating a chat message with 100KB content -> DENIED by `content.size() <= 15000`.
10. **Client Timestamp Forgery**: Creating a practice attempt with backdated `createdAt` -> DENIED by `createdAt == request.time`.
11. **Non-Admin Curriculum Tampering**: Regular student attempting to create or edit `/lessons/l1` or `/questions/q1` -> DENIED.
12. **Array Element Type Poisoning**: Updating `completedLessonIds` with `[12345]` instead of strings -> DENIED by array element type check.

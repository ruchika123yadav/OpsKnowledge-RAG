# Access and secret rotation
All production data jobs use managed identity when available. Never store a service credential in a notebook, Git repository or error log. On suspected disclosure, rotate the secret, invalidate the old token and inspect audit records for unauthorized access. Document the rotation time and owner in the incident record.

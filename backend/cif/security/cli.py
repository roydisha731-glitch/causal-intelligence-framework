"""CLI helper for securely bootstrapping an Admin account or provisioning password-based Reviewers locally.

Usage (from backend/):
  python -m cif.security.cli bootstrap-admin --username admin --email admin@example.org
  python -m cif.security.cli create-reviewer --email reviewer@university.edu --days 14
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys

from cif.core.config import CIFSettings
from cif.security.models import CreateReviewerRequest
from cif.security.service import SecurityService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CIF Security & Access-Control Administration CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_admin = sub.add_parser("bootstrap-admin", help="Create an initial CIF Admin account")
    p_admin.add_argument("--username", default=os.environ.get("CIF_BOOTSTRAP_ADMIN_USERNAME", "admin"))
    p_admin.add_argument("--email", default=os.environ.get("CIF_BOOTSTRAP_ADMIN_EMAIL"))

    p_rev = sub.add_parser("create-reviewer", help="Create a time-limited Academic Reviewer account (email + password)")
    p_rev.add_argument("--email", required=True)
    p_rev.add_argument("--username", default=None)
    p_rev.add_argument("--days", type=int, default=14)
    p_rev.add_argument("--notes", default="")

    args = parser.parse_args(argv)
    settings = CIFSettings.from_yaml_and_env()
    security = SecurityService(settings)

    if args.command == "bootstrap-admin":
        password = os.environ.get("CIF_BOOTSTRAP_ADMIN_PASSWORD")
        if not password:
            password = getpass.getpass(f"Enter strong password for Admin '{args.username}' (min 12 chars): ")
            confirm = getpass.getpass("Confirm password: ")
            if password != confirm:
                print("Error: passwords did not match.", file=sys.stderr)
                return 1
        try:
            user = security.bootstrap_admin(username=args.username, password=password, email=args.email)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Created Admin user '{user.username}' (user_id={user.user_id}).")
        return 0

    if args.command == "create-reviewer":
        password = getpass.getpass(f"Enter strong password for Reviewer '{args.email}' (min 12 chars): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Error: passwords did not match.", file=sys.stderr)
            return 1
        res = security.create_reviewer(
            CreateReviewerRequest(
                username=args.username,
                email=args.email,
                password=password,
                expires_in_days=args.days,
                notes=args.notes,
            ),
            created_by="cli-admin",
        )
        print(f"Created Reviewer '{res.user.email}' (user_id={res.user.user_id}, expires={res.user.expires_at}).")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

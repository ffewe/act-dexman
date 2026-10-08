"""Compatibility entry point for the real-time policy deployment runner.

Use ``bare_hand_combined_policy.py`` for the implementation and documentation.
This filename is kept close to the human teleoperation runner so deployment
scripts can switch between the two explicitly.
"""

from bare_hand_combined_policy import main


if __name__ == "__main__":
    raise SystemExit(main())

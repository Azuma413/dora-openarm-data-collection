import os

# Tests build PolicyNode with the default arguments; keep them from recording runs
# into out/policy-runs (runlog.py) of the checkout they run in.
os.environ.setdefault("POLICY_RUN_LOG", "off")

"""Runs on Kaggle's GPU: continues the large model from its last checkpoint.

Pushed by .github/workflows/kaggle.yml. It holds no password: the repository and its releases are
public, and the workflow fetches the results from Kaggle and publishes them.
"""
import subprocess
import urllib.error
import urllib.request

REPO = "https://github.com/promikailamin/pixelx_ai"
HOURS = "4.5"
STAGE = "base"         # the workflow writes "context" here for the second stage


def run(*command):
    subprocess.run(command, check=True)


run("git", "clone", "-q", "--depth", "1", REPO, "/tmp/pixelx_ai")
resume = []
for release in (["model-context"] if STAGE == "context" else []) + ["model-large"]:
    try:
        urllib.request.urlretrieve(REPO + "/releases/download/" + release + "/checkpoint.pt", "/tmp/checkpoint.pt")
        resume = ["--resume", "/tmp/checkpoint.pt"]
        print("continuing from", release)
        break
    except urllib.error.HTTPError as e:
        if e.code != 404:       # anything else must not restart the model from nothing
            raise
if STAGE == "context" and not resume:
    raise SystemExit("the second stage needs the large model's checkpoint")
context = ["--context", "/tmp/pixelx_ai/data3"] if STAGE == "context" else []
run("python", "-u", "/tmp/pixelx_ai/pxai/train.py", "--data", "/tmp/pixelx_ai/data2", "--out", "/kaggle/working",
    "--size", "large", "--hours", HOURS, *resume, *context)

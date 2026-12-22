import argparse
import yaml
from asthma.data import preprocess_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--task", choices=["severity", "icbhi"], default="severity")
ap.add_argument("--config", default="config.yaml")
args = ap.parse_args()
preprocess_manifest(args.manifest, args.out, yaml.safe_load(open(args.config)), args.task)

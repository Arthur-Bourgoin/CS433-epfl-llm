"""Use the cluster's existing CA bundle for certifi-based HTTPS clients.

Opt-in through CLUSTER_CA_BUNDLE; certificate verification remains enabled.
The fixed dataset/tokenizer scripts use certifi explicitly, hence SSL_CERT_FILE
alone does not configure all their HTTPS requests.
"""
import os

bundle = os.environ.get("CLUSTER_CA_BUNDLE")
if bundle:
    import certifi
    certifi.where = lambda: bundle

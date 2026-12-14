"""Génère un faux fichier au format Zeek conn.log.labeled pour tester le pipeline."""
import numpy as np, pandas as pd, os
rng = np.random.default_rng(0)
os.makedirs("data/synthetic", exist_ok=True)
rows = []
for ip in range(40):
    mal = ip % 2 == 0
    for t in range(400):
        rows.append({
            "ts": 1.5e9 + ip * 1e4 + t, "uid": f"C{ip}_{t}", "id.orig_h": f"192.168.1.{ip}",
            "id.orig_p": rng.integers(1024, 65535), "id.resp_h": "10.0.0.1",
            "id.resp_p": rng.choice([23, 80, 6667]) if mal else rng.choice([443, 53, 80]),
            "proto": "tcp" if rng.random() > .2 else "udp", "service": "-" if mal else "http",
            "duration": rng.exponential(0.1 if mal else 2.0), "orig_bytes": rng.integers(0, 80 if mal else 5000),
            "resp_bytes": 0 if mal else rng.integers(0, 20000), "conn_state": "S0" if mal else "SF",
            "missed_bytes": 0, "orig_pkts": rng.integers(1, 3 if mal else 40), "orig_ip_bytes": 60,
            "resp_pkts": 0 if mal else rng.integers(1, 40), "resp_ip_bytes": 0 if mal else 900,
            "label": "Malicious" if mal else "Benign",
            "detailed-label": "PartOfAHorizontalPortScan" if mal else "-"})
df = pd.DataFrame(rows)
df.to_csv("data/synthetic/conn_synthetic.csv", index=False)
print(len(df), "lignes ->", "data/synthetic/conn_synthetic.csv")

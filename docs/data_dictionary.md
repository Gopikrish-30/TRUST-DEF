# Data Dictionary — NF-ToN-IoT-v2

Authoritative reference for the 43 NetFlow v2 features, the two label columns, and
the leakage policy that reduces them to the 37 features fed to models.

Source of feature definitions: Sarhan, Layeghy & Portmann (2022), *Towards a
Standard Feature Set for Network Intrusion Detection System Datasets*, and the
`NetFlow_v2_Features.csv` shipped in the dataset's BagIt provenance folder.

File: `data/raw/NF-ToN-IoT-v2.csv` — 45 columns = 43 features + `Label` + `Attack`.

---

## 1. Label columns

| Column | Type | Meaning |
|---|---|---|
| `Label` | int {0,1} | 0 = benign, 1 = attack (binary task target) |
| `Attack` | string | attack family or `Benign` (multiclass task target) |

### Classes (actual dataset casing) and official counts

| Class | Count | Role |
|---|---|---|
| `Benign` | 6,099,469 | negative class |
| `scanning` | 3,781,419 | known |
| `xss` | 2,455,020 | known |
| `ddos` | 2,026,234 | known |
| `password` | 1,153,323 | known |
| `dos` | 712,609 | **held out (unknown-attack)** |
| `injection` | 684,465 | **held out (unknown-attack)** |
| `backdoor` | 16,809 | known (rare) |
| `mitm` | 7,723 | known (rare) |
| `ransomware` | 3,425 | known (rare) |

Note the mixed casing in the raw file: `Benign` is capitalised; attack families are
lowercase. The config encodes this exactly.

---

## 2. The 43 NetFlow features

Legend for **Policy**: `model` = used as a model feature; `drop:id` = dropped as an
identifier; `drop:ttl` = dropped as a label-leaking TTL feature; `group` = also used
as the leakage-aware grouping key (not a model feature).

| # | Feature | Description | Policy |
|---|---|---|---|
| 1 | IPV4_SRC_ADDR | IPv4 source address | drop:id, group |
| 2 | IPV4_DST_ADDR | IPv4 destination address | drop:id, group |
| 3 | L4_SRC_PORT | source port | drop:id |
| 4 | L4_DST_PORT | destination port | drop:id |
| 5 | PROTOCOL | IP protocol byte | model |
| 6 | L7_PROTO | layer-7 protocol (numeric) | model |
| 7 | IN_BYTES | incoming bytes | model (log1p) |
| 8 | OUT_BYTES | outgoing bytes | model (log1p) |
| 9 | IN_PKTS | incoming packets | model (log1p) |
| 10 | OUT_PKTS | outgoing packets | model (log1p) |
| 11 | FLOW_DURATION_MILLISECONDS | flow duration (ms) | model (log1p) |
| 12 | TCP_FLAGS | cumulative TCP flags | model |
| 13 | CLIENT_TCP_FLAGS | cumulative client TCP flags | model |
| 14 | SERVER_TCP_FLAGS | cumulative server TCP flags | model |
| 15 | DURATION_IN | client→server stream duration (ms) | model |
| 16 | DURATION_OUT | server→client stream duration (ms) | model |
| 17 | MIN_TTL | min flow TTL | drop:ttl |
| 18 | MAX_TTL | max flow TTL | drop:ttl |
| 19 | LONGEST_FLOW_PKT | longest packet (bytes) | model (log1p) |
| 20 | SHORTEST_FLOW_PKT | shortest packet (bytes) | model (log1p) |
| 21 | MIN_IP_PKT_LEN | smallest IP packet length | model |
| 22 | MAX_IP_PKT_LEN | largest IP packet length | model |
| 23 | SRC_TO_DST_SECOND_BYTES | src→dst bytes/sec | model (log1p) |
| 24 | DST_TO_SRC_SECOND_BYTES | dst→src bytes/sec | model (log1p) |
| 25 | RETRANSMITTED_IN_BYTES | retransmitted bytes (src→dst) | model |
| 26 | RETRANSMITTED_IN_PKTS | retransmitted packets (src→dst) | model |
| 27 | RETRANSMITTED_OUT_BYTES | retransmitted bytes (dst→src) | model |
| 28 | RETRANSMITTED_OUT_PKTS | retransmitted packets (dst→src) | model |
| 29 | SRC_TO_DST_AVG_THROUGHPUT | src→dst avg throughput (bps) | model (log1p) |
| 30 | DST_TO_SRC_AVG_THROUGHPUT | dst→src avg throughput (bps) | model (log1p) |
| 31 | NUM_PKTS_UP_TO_128_BYTES | packets ≤128 B | model |
| 32 | NUM_PKTS_128_TO_256_BYTES | packets 128–256 B | model |
| 33 | NUM_PKTS_256_TO_512_BYTES | packets 256–512 B | model |
| 34 | NUM_PKTS_512_TO_1024_BYTES | packets 512–1024 B | model |
| 35 | NUM_PKTS_1024_TO_1514_BYTES | packets 1024–1514 B | model |
| 36 | TCP_WIN_MAX_IN | max TCP window (src→dst) | model |
| 37 | TCP_WIN_MAX_OUT | max TCP window (dst→src) | model |
| 38 | ICMP_TYPE | ICMP type*256 + code | model |
| 39 | ICMP_IPV4_TYPE | ICMP type | model |
| 40 | DNS_QUERY_ID | DNS query transaction id | model |
| 41 | DNS_QUERY_TYPE | DNS query type | model |
| 42 | DNS_TTL_ANSWER | TTL of first A record | model |
| 43 | FTP_COMMAND_RET_CODE | FTP command return code | model |

**Totals:** 43 features − 4 identifiers − 2 TTL = **37 model features**.

---

## 3. Leakage policy rationale

- **Identifiers dropped** (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`,
  `L4_DST_PORT`): a model can memorise which hosts/ports attack, inflating results
  and failing to generalise. Confirmed by our audit (ports show the highest
  residual label correlation: `L4_DST_PORT` r≈0.55, `L4_SRC_PORT` r≈−0.51).
- **TTL dropped** (`MIN_TTL`, `MAX_TTL`): Sarhan et al. report TTL features as
  *extremely* correlated with the label in this dataset family; keeping them lets
  the classifier shortcut on a near-label feature.
- **IP addresses reused as the grouping key**: flows sharing a `(src,dst)` host
  pair are correlated, so they must not straddle train/test. We compute a group id
  from the IP columns and assign whole groups to a single partition. This is a
  *leakage-prevention* use, not a model-feature use.

After dropping identifiers + TTL, the audit found **no feature with |r| > 0.9**,
indicating no remaining trivial label shortcut among the 37 model features.

---

## 4. Preprocessing applied (fit on train only)

1. **Median imputation** (dataset has no missing values, but the step guards
   against future inputs).
2. **log1p** on the heavy-tailed volume/throughput/duration features marked
   `(log1p)` above, after clipping negatives to 0.
3. **StandardScaler** (zero mean, unit variance) estimated on train.

Fitted transformer and the exact feature schema are persisted to
`data/processed/` for inference parity and provenance.

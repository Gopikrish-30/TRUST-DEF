"""Checksum-pinned natural-language behavioural descriptions for NetFlow classes.

Three independent neutral templates are provided for every class across both
NF-ToN-IoT-v2 and NF-UNSW-NB15-v2 so zero-shot Flow-Text models can report
prompt/description sensitivity (mean +/- std) without cherry-picking wording.

Leakage guard: descriptions describe protocol and transport dynamics ONLY --
no dataset names, no IP addresses, no port numbers, and no TTL shortcuts.
"""
from __future__ import annotations

import hashlib
import json

TEMPLATES = ("technical_netflow", "concise_mitre", "behavioral_minimal")

TON_IOT_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "Benign": {
        "technical_netflow": "Normal bidirectional network communication with balanced packet exchanges, standard TCP handshake and termination flags, moderate throughput, and typical session duration.",
        "concise_mitre": "Authorized routine benign traffic exhibiting regular client-server request-response transport dynamics without anomalous flooding or probing.",
        "behavioral_minimal": "Normal regular bidirectional network flow.",
    },
    "backdoor": {
        "technical_netflow": "Covert persistent command-and-control network flow characterized by low-volume periodic or asymmetric bidirectional exchanges, small payload packets, and prolonged idle session timing.",
        "concise_mitre": "Persistence and command-and-control backdoor channel maintaining stealthy bidirectional control traffic between endpoints.",
        "behavioral_minimal": "Stealthy low-volume persistent remote control channel.",
    },
    "ddos": {
        "technical_netflow": "Distributed volumetric flooding traffic generating very high inbound packet rates, bursty throughput spikes, short flow durations, and predominantly small uniform packets with incomplete handshakes.",
        "concise_mitre": "Distributed denial-of-service network flood saturating target bandwidth or connection tables through high-rate coordinated packet bursts.",
        "behavioral_minimal": "High-rate distributed volumetric flood with incomplete flows.",
    },
    "dos": {
        "technical_netflow": "Single-source denial-of-service traffic producing aggressive repeated flow bursts, elevated packet-to-byte ratio, high inbound throughput, frequent retransmissions, or prolonged half-open states.",
        "concise_mitre": "Endpoint denial-of-service resource exhaustion overwhelming availability via repeated high-volume or slow-rate connection requests.",
        "behavioral_minimal": "Intensive single-source flooding or resource exhaustion flow.",
    },
    "injection": {
        "technical_netflow": "Application-layer payload injection flow exhibiting structured request-response exchanges over established TCP sessions with elevated inbound query bytes, variable packet lengths, and asymmetric server replies.",
        "concise_mitre": "Code or command injection exploit delivering crafted input payloads inside an established client-server session to alter execution.",
        "behavioral_minimal": "Crafted payload injection inside an established TCP session.",
    },
    "mitm": {
        "technical_netflow": "Man-in-the-middle interception flow displaying relayed bidirectional traffic, subtle timing delays, altered throughput symmetry, duplicate acknowledgments, or unexpected packet retransmissions.",
        "concise_mitre": "Adversary-in-the-middle traffic interception and relay positioned between communicating hosts to eavesdrop or modify data in transit.",
        "behavioral_minimal": "Intercepted relayed flow with anomalous timing and retransmissions.",
    },
    "password": {
        "technical_netflow": "Automated credential brute-force and password guessing traffic featuring repeated short-lived bidirectional login attempts, small uniform request and response packets, and frequent session resets.",
        "concise_mitre": "Brute-force credential access rapidly testing repeated authentication attempts across consecutive short TCP sessions.",
        "behavioral_minimal": "Repeated short authentication attempts with small packets.",
    },
    "ransomware": {
        "technical_netflow": "Malware extortion and payload staging flow combining asymmetric inbound-outbound byte transfers, larger multi-packet data blocks, retransmissions, and sustained session activity typical of file transfer or signaling.",
        "concise_mitre": "Ransomware impact and staging traffic conducting encrypted command signaling or high-payload bulk file manipulation.",
        "behavioral_minimal": "Bulk payload transfer and malware signaling flow.",
    },
    "scanning": {
        "technical_netflow": "Network reconnaissance probing traffic composed of extremely brief single- or few-packet flows, minimal byte payloads, asymmetric outbound replies, and SYN, RST, or zeroed control flags.",
        "concise_mitre": "Active scanning and service discovery probing host reachability with minimal packets and abrupt connection resets.",
        "behavioral_minimal": "Brief low-byte reconnaissance probe with SYN or RST flags.",
    },
    "xss": {
        "technical_netflow": "Cross-site scripting web traffic carrying moderate-length inbound script payloads over completed TCP sessions followed by asymmetric larger outbound HTTP document responses and clean teardown.",
        "concise_mitre": "Client-side web script injection embedding executable markup within standard application request-response exchanges.",
        "behavioral_minimal": "Moderate web request carrying embedded script payload with larger reply.",
    },
}

UNSW_NB15_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "Benign": {
        "technical_netflow": "Normal bidirectional network communication with balanced packet exchanges, standard TCP handshake and termination flags, moderate throughput, and typical session duration.",
        "concise_mitre": "Authorized routine benign traffic exhibiting regular client-server request-response transport dynamics without anomalous flooding or probing.",
        "behavioral_minimal": "Normal regular bidirectional network flow.",
    },
    "Fuzzers": {
        "technical_netflow": "Automated fuzzing traffic sending varied irregular packet lengths, malformed or randomized payload bursts, elevated retransmissions, and repeated short connections to trigger software errors.",
        "concise_mitre": "Vulnerability probing via randomized malformed inputs causing repeated abnormal packet sizes and abrupt session closures.",
        "behavioral_minimal": "Randomized malformed probe packets with irregular sizes.",
    },
    "Analysis": {
        "technical_netflow": "Passive and active traffic analysis probing exhibiting compact header-dominant flows, brief durations, low payload volumes, and repetitive enumeration exchanges.",
        "concise_mitre": "Network traffic analysis and service enumeration collecting protocol metadata through brief low-volume probes.",
        "behavioral_minimal": "Brief low-volume enumeration and analysis probe.",
    },
    "Backdoor": {
        "technical_netflow": "Covert persistent command-and-control network flow characterized by low-volume periodic or asymmetric bidirectional exchanges, small payload packets, and prolonged idle session timing.",
        "concise_mitre": "Persistence and command-and-control backdoor channel maintaining stealthy bidirectional control traffic between endpoints.",
        "behavioral_minimal": "Stealthy low-volume persistent remote control channel.",
    },
    "DoS": {
        "technical_netflow": "Single-source denial-of-service traffic producing aggressive repeated flow bursts, elevated packet-to-byte ratio, high inbound throughput, frequent retransmissions, or prolonged half-open states.",
        "concise_mitre": "Endpoint denial-of-service resource exhaustion overwhelming availability via repeated high-volume or slow-rate connection requests.",
        "behavioral_minimal": "Intensive single-source flooding or resource exhaustion flow.",
    },
    "Exploits": {
        "technical_netflow": "Targeted software exploitation flow over established TCP sessions with crafted multi-packet inbound payloads, irregular packet-size distributions, and asymmetric server response sizes.",
        "concise_mitre": "Exploitation of public-facing or remote services transmitting weaponized payloads inside established network connections.",
        "behavioral_minimal": "Weaponized exploit payload over an established connection.",
    },
    "Generic": {
        "technical_netflow": "Generic protocol-agnostic attack flow exhibiting repetitive high-rate compact packet patterns, consistent payload lengths, and rapid short-duration connection turnover.",
        "concise_mitre": "Automated generic attack technique targeting cryptographic or protocol weaknesses with repetitive high-frequency requests.",
        "behavioral_minimal": "Repetitive high-frequency protocol-agnostic attack flow.",
    },
    "Reconnaissance": {
        "technical_netflow": "Network reconnaissance probing traffic composed of extremely brief single- or few-packet flows, minimal byte payloads, asymmetric outbound replies, and SYN, RST, or zeroed control flags.",
        "concise_mitre": "Active scanning and service discovery probing host reachability with minimal packets and abrupt connection resets.",
        "behavioral_minimal": "Brief low-byte reconnaissance probe with SYN or RST flags.",
    },
    "Shellcode": {
        "technical_netflow": "Compact shellcode delivery flow sending dense binary-sized packets over established sessions followed by short bidirectional control responses.",
        "concise_mitre": "Execution staging delivering compact machine-code payloads inside a session to obtain remote command execution.",
        "behavioral_minimal": "Compact binary payload staging for remote execution.",
    },
    "Worms": {
        "technical_netflow": "Self-propagating worm traffic combining rapid repetitive scanning bursts with outbound binary payload replication transfers across multiple short connections.",
        "concise_mitre": "Lateral self-propagation replicating malware payloads rapidly across hosts following automated connection discovery.",
        "behavioral_minimal": "Self-propagating bursty scan and payload replication flow.",
    },
}


def get_descriptions(dataset: str, classes: list[str], template: str = "technical_netflow") -> list[str]:
    """Return ordered behavioural descriptions for the requested dataset & template."""
    if template not in TEMPLATES:
        raise ValueError(f"Unknown template {template!r}; expected one of {TEMPLATES}")
    if "ton" in dataset.lower():
        bank = TON_IOT_DESCRIPTIONS
    elif "unsw" in dataset.lower():
        bank = UNSW_NB15_DESCRIPTIONS
    else:
        raise ValueError(f"No description bank registered for dataset {dataset!r}")
    out: list[str] = []
    for c in classes:
        if c not in bank:
            raise KeyError(f"Class {c!r} missing from {dataset} description bank")
        out.append(bank[c][template])
    return out


def descriptions_sha256() -> str:
    """Deterministic SHA-256 fingerprint of all description banks and templates."""
    payload = {"ton": TON_IOT_DESCRIPTIONS, "unsw": UNSW_NB15_DESCRIPTIONS}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

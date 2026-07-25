"""Query expansion using a hand-built 3GPP abbreviation and synonym map.

Spec queries are dominated by terminology: an engineer types "RACH" and the
clause says "random access procedure"; they type "conditional handover" and the
clause says "CHO" and "condReconfig". A small curated map closes most of that
gap before BM25 ever runs, and unlike a learned expansion model it is auditable
and deterministic.

The map is intentionally bidirectional for the common pairs: expanding "RRC" to
"radio resource control" and "radio resource control" back to "RRC" both help,
because the corpus mixes the two forms exactly as real specifications do.
"""

from __future__ import annotations

import re

#: Phrase (lowercase, whitespace-normalised) -> extra terms appended to the query.
#: Multi-word keys are matched as n-grams, longest first.
EXPANSION_MAP: dict[str, list[str]] = {
    # --- Protocol layers and entities -------------------------------------
    "rrc": ["radio resource control", "RRCSetup", "RRCReconfiguration"],
    "radio resource control": ["RRC"],
    "mac": ["medium access control", "MAC CE", "MAC PDU"],
    "medium access control": ["MAC"],
    "rlc": ["radio link control"],
    "radio link control": ["RLC"],
    "pdcp": ["packet data convergence protocol"],
    "sdap": ["service data adaptation protocol", "QoS flow"],
    "nas": ["non-access stratum", "5GMM"],
    "as": ["access stratum"],
    # --- Architecture ------------------------------------------------------
    "cu": ["central unit", "gNB-CU", "CU-CP", "CU-UP"],
    "du": ["distributed unit", "gNB-DU"],
    "gnb": ["gNB", "NG-RAN node", "base station"],
    "ng-ran": ["NG-RAN", "gNB", "ng-eNB"],
    "cu/du split": ["gNB-CU", "gNB-DU", "F1 interface", "functional split"],
    "f1ap": ["F1 Application Protocol", "F1AP", "F1 SETUP", "gNB-DU"],
    "ngap": ["NG Application Protocol", "NGAP", "AMF", "NG interface"],
    "xnap": ["Xn Application Protocol", "XnAP", "Xn interface"],
    "e1ap": ["E1 Application Protocol", "CU-CP", "CU-UP"],
    "amf": ["Access and Mobility Management Function", "AMF", "NGAP"],
    "upf": ["User Plane Function", "UPF", "GTP-U"],
    "pdu session": ["PDU session", "QoS flow", "DRB", "SDAP"],
    # --- Physical layer and scheduling -------------------------------------
    "pdcch": ["physical downlink control channel", "DCI", "CORESET", "search space"],
    "pdsch": ["physical downlink shared channel", "downlink data", "resource allocation"],
    "pucch": ["physical uplink control channel", "UCI", "HARQ-ACK", "SR"],
    "pusch": ["physical uplink shared channel", "uplink data", "grant"],
    "prach": ["physical random access channel", "preamble", "RACH"],
    "rach": ["random access", "PRACH", "preamble", "Msg1", "MsgA"],
    "random access": ["RACH", "PRACH", "preamble", "RAR", "Msg3"],
    "dci": ["downlink control information", "PDCCH", "DCI format"],
    "uci": ["uplink control information", "PUCCH", "HARQ-ACK", "CSI report"],
    "coreset": ["control resource set", "CORESET", "PDCCH", "search space"],
    "search space": ["search space set", "PDCCH monitoring", "CORESET"],
    "bwp": ["bandwidth part", "BWP", "initial BWP", "active BWP"],
    "bandwidth part": ["BWP"],
    "ssb": ["SS/PBCH block", "synchronization signal block", "MIB", "PBCH"],
    "csi-rs": ["channel state information reference signal", "CSI-RS", "CSI report"],
    "csi": ["channel state information", "CQI", "PMI", "RI", "CSI report"],
    "csi report": ["CSI reporting", "CQI", "PMI", "RI", "CSI-RS", "aperiodic"],
    "srs": ["sounding reference signal", "SRS resource"],
    "dmrs": ["demodulation reference signal", "DM-RS"],
    "tbs": ["transport block size", "TBS determination"],
    "mcs": ["modulation and coding scheme", "MCS index", "MCS table"],
    "harq": ["hybrid ARQ", "HARQ process", "HARQ-ACK", "retransmission"],
    "power control": ["transmit power", "pathloss", "TPC command", "P_CMAX"],
    "timing advance": ["TA", "timing advance command", "TAG"],
    # --- Idle / connected mode procedures ----------------------------------
    "mib": ["master information block", "MIB", "PBCH"],
    "sib": ["system information block", "SIB1", "system information"],
    "sib1": ["SIB1", "system information block 1", "cell selection", "servingCellConfigCommon"],
    "system information": ["SIB", "SIB1", "MIB", "SI message"],
    "drx": ["discontinuous reception", "DRX cycle", "onDuration", "drx-InactivityTimer"],
    "bsr": ["buffer status report", "BSR", "logical channel group"],
    "sr": ["scheduling request", "SR", "PUCCH"],
    "phr": ["power headroom report", "PHR"],
    "measurement report": ["measReport", "measurement reporting", "reportConfig", "event A3"],
    "measurement configuration": ["measConfig", "measObject", "reportConfig", "measId"],
    "handover": ["mobility", "reconfiguration with sync", "target cell", "HO"],
    "conditional handover": ["CHO", "condReconfig", "conditional reconfiguration", "execution condition"],
    "cho": ["conditional handover", "condReconfig", "execution condition"],
    "reestablishment": ["re-establishment", "RRCReestablishmentRequest", "radio link failure"],
    "rlf": ["radio link failure", "T310", "out-of-sync"],
    "beam failure": ["beam failure recovery", "BFR", "candidate beam"],
    "paging": ["paging occasion", "PO", "P-RNTI", "paging frame"],
    "rna": ["RAN notification area", "RNA update", "INACTIVE"],
    # --- States and identities ---------------------------------------------
    "inactive": ["RRC_INACTIVE", "I-RNTI", "suspend", "resume"],
    "idle": ["RRC_IDLE", "cell selection", "camped"],
    "connected": ["RRC_CONNECTED", "SRB", "DRB"],
    "rnti": ["RNTI", "C-RNTI", "RA-RNTI", "P-RNTI", "SI-RNTI"],
    "srb": ["signalling radio bearer", "SRB0", "SRB1", "SRB2"],
    "drb": ["data radio bearer", "DRB", "QoS flow"],
    "am": ["acknowledged mode", "RLC AM", "status report", "ARQ"],
    "um": ["unacknowledged mode", "RLC UM"],
    "rlc am": ["acknowledged mode", "status report", "poll", "ARQ"],
    "rlc um": ["unacknowledged mode", "RLC UM"],
    "tm": ["transparent mode", "RLC TM"],
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9./\-]*")
_MAX_NGRAM = 3


def _normalise(token: str) -> str:
    return token.lower().strip(".,;:()[]")


def expansion_terms(query: str) -> list[str]:
    """Return the extra terms the map contributes for ``query``.

    Args:
        query: The raw user question.

    Returns:
        Extra terms, de-duplicated and in first-match order.
    """
    tokens = [_normalise(token) for token in _TOKEN_RE.findall(query)]
    added: list[str] = []
    seen: set[str] = set()

    for start in range(len(tokens)):
        for size in range(min(_MAX_NGRAM, len(tokens) - start), 0, -1):
            phrase = " ".join(tokens[start : start + size])
            for term in EXPANSION_MAP.get(phrase, []):
                key = term.lower()
                if key not in seen:
                    seen.add(key)
                    added.append(term)
    return added


def expand_query(query: str) -> str:
    """Append mapped synonyms and abbreviations to the query.

    The original wording is always kept first so exact terminology still
    dominates the BM25 score; expansions only add recall.

    Args:
        query: The raw user question.

    Returns:
        The expanded query string.
    """
    added = expansion_terms(query)
    if not added:
        return query
    return f"{query} {' '.join(added)}"

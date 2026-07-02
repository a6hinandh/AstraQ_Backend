"""
backend/api/glossary.py
Deterministic glossary answers for common MOSDAC terms.
No Gemini call needed.
"""

import re
from typing import Optional, Tuple

_GLOSSARY = {
    "insat": (
        "INSAT (Indian National Satellite System) is a series of multipurpose "
        "geostationary satellites operated by ISRO for meteorology, telecommunications, "
        "and search-and-rescue services over the Indian subcontinent."
    ),
    "insat-3d": (
        "INSAT-3D is an advanced meteorological satellite in the INSAT series, "
        "launched in 2013. It carries an Imaging Radiometer and an Atmospheric "
        "Sounder to provide images of Earth and atmospheric parameters such as "
        "SST, cloud motion vectors, and water vapour estimation."
    ),
    "insat-3dr": (
        "INSAT-3DR is a follow-on meteorological satellite to INSAT-3D, launched in 2016. "
        "It carries an Imaging Radiometer and a Sounder, providing sea surface temperature, "
        "upper tropospheric humidity, and atmospheric motion vector products."
    ),
    "mosdac": (
        "MOSDAC (Meteorological and Oceanographic Satellite Data Archival Centre) is "
        "India's data portal managed by ISRO for accessing meteorological, oceanographic, "
        "and land-surface satellite data products from missions such as INSAT, Oceansat, "
        "Megha-Tropiques, and ScatSat."
    ),
    "sst": (
        "SST (Sea Surface Temperature) is a measure of the temperature of the ocean's "
        "surface layer. Satellite-derived SST products from Indian missions like INSAT-3D "
        "and Oceansat-2 use thermal infrared channels to provide spatially resolved "
        "temperature maps for oceanography and weather forecasting."
    ),
    "uth": (
        "UTH (Upper Tropospheric Humidity) measures how much water vapour is "
        "present in the middle and upper layers of the atmosphere. It is derived "
        "from satellite infrared channels and helps meteorologists track large-scale "
        "moisture patterns and convective activity like thunderstorms."
    ),
    "amv": (
        "AMV (Atmospheric Motion Vectors) are wind vectors derived by tracking "
        "cloud features or moisture patterns in sequential satellite images. They "
        "provide wind speed and direction at various atmospheric levels and are "
        "widely used in numerical weather prediction models."
    ),
    "olr": (
        "OLR (Outgoing Longwave Radiation) is the heat energy emitted by Earth's "
        "surface and atmosphere into space. Low OLR values usually indicate tall, "
        "cold cloud tops associated with intense tropical storms and deep convection."
    ),
    "tir": (
        "TIR (Thermal Infrared) refers to the infrared wavelength band (typically "
        "10-12 microns) used by satellite sensors to measure surface and cloud-top "
        "temperatures. TIR channels are the primary data source for SST, cloud "
        "detection, and fire detection products."
    ),
    "wv": (
        "WV (Water Vapour) channels on meteorological satellites observe moisture "
        "in the middle and upper atmosphere. Water vapour imagery helps meteorologists "
        "track jet streams, dry air intrusions, and the early stages of cyclone development."
    ),
}

_PATTERN = re.compile(
    r"^(?:what\s+(?:is|are)|whats|what's|define)\s+",
    re.IGNORECASE,
)


def lookup_glossary(question: str) -> Optional[Tuple[str, str]]:
    """
    Check if the question is a simple glossary lookup.
    Returns (normalized_term, answer) or None.
    Only matches "what is X", "what are X", "whats X", "define X" patterns.
    """
    q = question.strip().rstrip("?.!")
    # Strip leading question phrase
    q = _PATTERN.sub("", q).strip().lower()

    if not q:
        return None

    # Direct match
    if q in _GLOSSARY:
        return q, _GLOSSARY[q]

    # Partial match — only if the stripped question is short and starts with the term
    # e.g., "insat 3d data" -> "insat-3d" (term is at the start)
    for term, answer in _GLOSSARY.items():
        if q.startswith(term) and len(q) - len(term) < 15:
            return term, answer

    return None

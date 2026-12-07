"""The User-Agent the gallery sends on HTTP requests (OData, tiles, Identity).

A named agent lets the volume servers' logs tell the gallery apart from the segmentation server and from scripts,
which all use Python's urllib.
"""

USER_AGENT = "Sam2Gallery"

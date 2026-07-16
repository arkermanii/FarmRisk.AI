"""FarmRisk.AI real-data connectors.

Each connector pulls a real external source, cleans and validates it, and lands
it in ``farmrisk.db`` with an explicit provenance tag — the first stage of the
production data pipeline that replaces the synthetic ``MOCK`` panel.
"""

# kg_pipeline/__init__.py
"""Knowledge Graph Pipeline for Astra-Q"""

# Lazy imports to avoid import-time failures when Neo4j is unreachable.
# Access via: from kg_pipeline.populate_kg import Neo4jPopulator
# Access via: from kg_pipeline.queries import COMMON_QUERIES

__all__ = ['Neo4jPopulator', 'COMMON_QUERIES']

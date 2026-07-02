#!/usr/bin/env python3
"""
scripts/inspect_kg_schema.py
Safely inspect Neo4j graph structure without exposing secrets.

Usage:
    python scripts/inspect_kg_schema.py

Outputs only safe metadata: labels, counts, relationship types, sample nodes/edges.
Does NOT print passwords, URIs with credentials, or full graph data.
"""

import os
import sys
from pathlib import Path

# Add repo root to path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")


def main():
    try:
        from neo4j import GraphDatabase
    except ImportError:
        print("ERROR: neo4j package not installed. Run: pip install neo4j")
        sys.exit(1)

    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    if not uri or not username or not password:
        print("ERROR: NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD must be set in .env")
        sys.exit(1)

    # Mask password for display
    masked_password = password[:2] + "***" if len(password) > 2 else "***"
    print(f"Connecting to Neo4j at: {uri}")
    print(f"Username: {username}")
    print(f"Password: {masked_password}")
    print()

    try:
        driver = GraphDatabase.driver(uri, auth=(username, password))
        # Verify connectivity
        driver.verify_connectivity()
        print("Connection successful!")
    except Exception as e:
        print(f"ERROR: Cannot connect to Neo4j: {type(e).__name__}")
        sys.exit(1)

    try:
        with driver.session() as session:
            # 1. Node labels and counts
            print("=" * 60)
            print("NODE LABELS AND COUNTS")
            print("=" * 60)
            result = session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count ORDER BY count DESC"
            )
            for record in result:
                print(f"  {record['label']:25s}: {record['count']:5d}")

            # 2. Relationship types and counts
            print()
            print("=" * 60)
            print("RELATIONSHIP TYPES AND COUNTS")
            print("=" * 60)
            result = session.run(
                "MATCH ()-[r]->() RETURN type(r) AS rel_type, count(r) AS count ORDER BY count DESC"
            )
            for record in result:
                print(f"  {record['rel_type']:25s}: {record['count']:5d}")

            # 3. Sample nodes per label (10 each)
            print()
            print("=" * 60)
            print("SAMPLE NODES (up to 10 per label)")
            print("=" * 60)

            result = session.run(
                "MATCH (n) RETURN DISTINCT labels(n)[0] AS label ORDER BY label"
            )
            labels = [record["label"] for record in result]

            for label in labels:
                print(f"\n  --- {label} ---")
                # Try common name properties
                for prop in ["name", "title", "id", "display_name", "product", "type"]:
                    result = session.run(
                        f"MATCH (n:{label}) WHERE n.{prop} IS NOT NULL "
                        f"RETURN DISTINCT n.{prop} AS val LIMIT 10"
                    )
                    vals = [record["val"] for record in result if record["val"]]
                    if vals:
                        print(f"  Property '{prop}':")
                        for v in vals:
                            print(f"    - {v}")
                        break
                else:
                    print("  (no name/title/id property found)")

            # 4. Sample relationships (10)
            print()
            print("=" * 60)
            print("SAMPLE RELATIONSHIPS (up to 10)")
            print("=" * 60)
            result = session.run(
                "MATCH (a)-[r]->(b) "
                "RETURN labels(a)[0] AS src_label, "
                "       coalesce(a.name, a.title, a.id) AS src_name, "
                "       type(r) AS rel_type, "
                "       labels(b)[0] AS tgt_label, "
                "       coalesce(b.name, b.title, b.id) AS tgt_name "
                "LIMIT 10"
            )
            for record in result:
                print(
                    f"  {record['src_label']}({record['src_name']}) "
                    f"-[{record['rel_type']}]-> "
                    f"{record['tgt_label']}({record['tgt_name']})"
                )

            # 5. Graph stats summary
            print()
            print("=" * 60)
            print("GRAPH STATS SUMMARY")
            print("=" * 60)
            result = session.run(
                "MATCH (n) WITH count(n) AS nodes "
                "MATCH ()-[r]->() RETURN nodes, count(r) AS relationships"
            )
            record = result.single()
            print(f"  Total nodes:       {record['nodes']}")
            print(f"  Total relationships: {record['relationships']}")

    except Exception as e:
        print(f"ERROR during inspection: {type(e).__name__}: {e}")
    finally:
        driver.close()
        print()
        print("Inspection complete.")


if __name__ == "__main__":
    main()

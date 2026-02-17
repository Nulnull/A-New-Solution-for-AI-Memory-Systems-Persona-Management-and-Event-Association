"""
Knowledge Graph Service: NetworkX-based in-memory graph with GraphML file persistence.

Provides:
  - Triplet storage (subject → relation → object)
  - Multi-hop neighborhood retrieval
  - Keyword-based node search
  - Session-isolated graphs (one .graphml file per session)
  - Associative memory retrieval for the reply pipeline

★ FIXED: Node ID normalization, immediate save, vis-network format consistency.

Place this file at: services/graph_service.py
"""
import logging
import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set

import networkx as nx

from app_config import DATA_DIR

logger = logging.getLogger(__name__)

GRAPH_DIR = DATA_DIR / "graphs"
GRAPH_DIR.mkdir(exist_ok=True)


def _graph_path(session_id: str) -> Path:
    """Return the .graphml file path for a given session."""
    return GRAPH_DIR / f"{session_id}.graphml"


# ─── Singleton ───────────────────────────────────────────────────────

_instance: Optional["GraphService"] = None


def get_graph_service() -> "GraphService":
    """Return the global GraphService singleton (lazy-init)."""
    global _instance
    if _instance is None:
        _instance = GraphService()
    return _instance


class GraphService:
    """
    In-memory directed graph backed by NetworkX.
    Each session has its own DiGraph, lazily loaded from a .graphml file.

    Node attributes:
      - label: str          (display name, e.g. "Luna")
      - node_type: str      (entity type, e.g. "Person", "Animal", "Food", ...)
      - properties: str     (JSON string for extra metadata)

    Edge attributes:
      - relation: str       (e.g. "HAS_PET", "IS_A", "EATS")
      - weight: float       (default 1.0; can be used for importance)
      - source_topic_id: str (which topic produced this edge)

    ★ FIX: All node IDs are normalized to lowercase+stripped for deduplication.
            Original casing is preserved in the `label` attribute.
    """

    def __init__(self):
        self._graphs: Dict[str, nx.DiGraph] = {}   # session_id → DiGraph
        self._lock = asyncio.Lock()
        self._dirty: Set[str] = set()               # sessions with unsaved changes

    # ─── Graph I/O ───────────────────────────────────────────────────

    def _load_graph(self, session_id: str) -> nx.DiGraph:
        """Load graph from disk, or create empty one."""
        path = _graph_path(session_id)
        if path.exists():
            try:
                G = nx.read_graphml(str(path))
                # NetworkX read_graphml returns generic graph, convert to DiGraph if needed
                if not isinstance(G, nx.DiGraph):
                    G = nx.DiGraph(G)
                logger.info(f"Graph loaded: {session_id} ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")

                # ★ FIX: Normalize all node IDs on load (in case of old data with mixed case)
                G = self._normalize_loaded_graph(G)
                return G
            except Exception as e:
                logger.error(f"Failed to load graph for {session_id}: {e}")
                return nx.DiGraph()
        return nx.DiGraph()

    @staticmethod
    def _normalize_loaded_graph(G: nx.DiGraph) -> nx.DiGraph:
        """
        ★ FIX: Re-normalize all node IDs to lowercase on load.
        This handles legacy data where node IDs might have mixed casing.
        """
        mapping = {}
        for node_id in list(G.nodes()):
            normalized = node_id.strip().lower()
            if normalized != node_id:
                mapping[node_id] = normalized

        if not mapping:
            return G  # Already normalized

        # Relabel nodes; if two nodes collapse into one, merge attributes
        new_G = nx.DiGraph()
        for node_id, attrs in G.nodes(data=True):
            norm_id = node_id.strip().lower()
            if new_G.has_node(norm_id):
                # Merge: keep the richer label
                existing = new_G.nodes[norm_id]
                if attrs.get("node_type", "Entity") != "Entity":
                    existing["node_type"] = attrs["node_type"]
                # Keep the latest label
                existing["label"] = attrs.get("label", node_id).strip()
            else:
                new_attrs = dict(attrs)
                if "label" not in new_attrs or not new_attrs["label"]:
                    new_attrs["label"] = node_id.strip()
                new_G.add_node(norm_id, **new_attrs)

        for u, v, edata in G.edges(data=True):
            norm_u = u.strip().lower()
            norm_v = v.strip().lower()
            if new_G.has_edge(norm_u, norm_v):
                # Strengthen existing
                new_G[norm_u][norm_v]["weight"] = new_G[norm_u][norm_v].get("weight", 1.0) + 0.5
            else:
                new_G.add_edge(norm_u, norm_v, **edata)

        logger.info(f"Normalized {len(mapping)} node IDs on load")
        return new_G

    def _ensure_graph(self, session_id: str) -> nx.DiGraph:
        """Get or load the graph for a session."""
        if session_id not in self._graphs:
            self._graphs[session_id] = self._load_graph(session_id)
        return self._graphs[session_id]

    def _save_graph_sync(self, session_id: str):
        """Synchronously write graph to disk."""
        if session_id not in self._graphs:
            return
        G = self._graphs[session_id]
        path = _graph_path(session_id)
        try:
            nx.write_graphml(G, str(path))
            logger.info(f"Graph saved: {session_id} → {path} ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")
        except Exception as e:
            logger.error(f"Failed to save graph for {session_id}: {e}")

    async def save(self, session_id: str):
        """Async save: offload to executor to avoid blocking."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._save_graph_sync, session_id)
        self._dirty.discard(session_id)

    async def save_all(self):
        """Save all dirty graphs."""
        for sid in list(self._dirty):
            await self.save(sid)

    # ─── Node Helpers ────────────────────────────────────────────────

    @staticmethod
    def _normalize_id(label: str) -> str:
        """
        ★ Normalize a label into a stable node ID.
        Lowercase, strip whitespace. This ensures 'Luna' and 'luna' map to same node.
        """
        if not label:
            return ""
        return label.strip().lower()

    def _ensure_node(self, G: nx.DiGraph, label: str, node_type: str = "Entity") -> str:
        """
        ★ Add node if not exists, return normalized node_id.
        The node_id is always lowercase; the display label preserves original casing.
        """
        node_id = self._normalize_id(label)
        if not node_id:
            return ""
        if not G.has_node(node_id):
            G.add_node(node_id, label=label.strip(), node_type=node_type, properties="{}")
            logger.debug(f"Graph node created: id='{node_id}', label='{label.strip()}', type={node_type}")
        else:
            # Update label to the latest casing, keep type if already richer
            existing_type = G.nodes[node_id].get("node_type", "Entity")
            if node_type != "Entity" or existing_type == "Entity":
                G.nodes[node_id]["node_type"] = node_type
            # Keep the most recent capitalization
            G.nodes[node_id]["label"] = label.strip()
        return node_id

    # ─── Core API ────────────────────────────────────────────────────

    async def add_triplet(
        self,
        session_id: str,
        source_label: str,
        relation: str,
        target_label: str,
        source_type: str = "Entity",
        target_type: str = "Entity",
        weight: float = 1.0,
        source_topic_id: str = "",
    ) -> Dict[str, str]:
        """
        Add a single triplet (source) --[relation]--> (target).
        Creates nodes if they don't exist.
        If edge already exists with same relation, increases weight.
        Returns {source_id, target_id, relation}.

        ★ FIX: Calls save_graph() immediately after modification.
        """
        async with self._lock:
            G = self._ensure_graph(session_id)
            src_id = self._ensure_node(G, source_label, source_type)
            tgt_id = self._ensure_node(G, target_label, target_type)
            if not src_id or not tgt_id:
                return {}

            # Check if edge with same relation already exists
            if G.has_edge(src_id, tgt_id):
                existing = G[src_id][tgt_id]
                if existing.get("relation", "") == relation:
                    # Strengthen existing edge
                    existing["weight"] = existing.get("weight", 1.0) + 0.5
                    logger.debug(f"Graph edge strengthened: ({src_id})--[{relation}]-->({tgt_id}) w={existing['weight']}")
                else:
                    # Different relation → use a multigraph-like approach:
                    # for simplicity, replace if the new weight is higher
                    if weight >= existing.get("weight", 1.0):
                        G[src_id][tgt_id]["relation"] = relation
                        G[src_id][tgt_id]["weight"] = weight
                        logger.debug(f"Graph edge replaced: ({src_id})--[{relation}]-->({tgt_id})")
            else:
                G.add_edge(
                    src_id, tgt_id,
                    relation=relation,
                    weight=weight,
                    source_topic_id=source_topic_id,
                )
                logger.debug(f"Graph edge added: ({src_id})--[{relation}]-->({tgt_id})")

            self._dirty.add(session_id)

            # ★ FIX: Immediately save to disk after each triplet addition
            self._save_graph_sync(session_id)
            self._dirty.discard(session_id)

            return {"source_id": src_id, "target_id": tgt_id, "relation": relation}

    async def add_triplets_batch(
        self,
        session_id: str,
        triplets: List[Dict[str, str]],
        source_topic_id: str = "",
    ) -> int:
        """
        Add multiple triplets at once.
        Each triplet dict: {source, relation, target, source_type?, target_type?}
        Returns number of triplets added.

        ★ FIX: Each triplet is added and the graph is saved at the end.
        """
        count = 0
        for t in triplets:
            source = t.get("source", "").strip()
            relation = t.get("relation", "").strip()
            target = t.get("target", "").strip()
            if not source or not relation or not target:
                logger.warning(f"Skipping incomplete triplet: {t}")
                continue

            result = await self.add_triplet(
                session_id=session_id,
                source_label=source,
                relation=relation,
                target_label=target,
                source_type=t.get("source_type", "Entity"),
                target_type=t.get("target_type", "Entity"),
                source_topic_id=source_topic_id,
            )
            if result:
                count += 1
                print(f"[Graph Service] Added triplet: ({result['source_id']}) --[{result['relation']}]--> ({result['target_id']})")

        # Final save (belt-and-suspenders, add_triplet already saves)
        await self.save(session_id)

        G = self._ensure_graph(session_id)
        print(f"[Graph Service] Batch complete: {count} triplets added. Graph now has {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        logger.info(f"Graph batch: {count} triplets added for session {session_id} "
                     f"(total: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")
        return count

    async def get_neighborhood(
        self,
        session_id: str,
        node_id: str = "",
        node_label: str = "",
        depth: int = 1,
        max_nodes: int = 50,
    ) -> Dict[str, Any]:
        """
        Get the subgraph around a center node up to `depth` hops.
        Returns vis-network-compatible {nodes: [...], edges: [...]}.

        ★ FIX: node_label is normalized before lookup.
        """
        G = self._ensure_graph(session_id)
        if not G.number_of_nodes():
            return {"nodes": [], "edges": []}

        # ★ FIX: Normalize the lookup key
        center = node_id or self._normalize_id(node_label)
        if center and center not in G:
            # Try a fuzzy match: check if the keyword is a substring of any node label
            found = None
            for nid, attrs in G.nodes(data=True):
                label = attrs.get("label", nid).lower()
                if center in label or label in center:
                    found = nid
                    break
            if found:
                center = found
            else:
                return {"nodes": [], "edges": []}

        if center:
            # Use ego_graph for neighborhood
            try:
                sub = nx.ego_graph(G.to_undirected(), center, radius=depth)
                # Limit nodes
                sub_nodes = list(sub.nodes())[:max_nodes]
            except Exception:
                sub_nodes = [center]
        else:
            # No center → return recent / high-degree nodes
            degree_sorted = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)
            sub_nodes = degree_sorted[:max_nodes]

        return self._subgraph_to_vis(G, sub_nodes, center)

    async def get_recent_graph(
        self,
        session_id: str,
        max_nodes: int = 30,
    ) -> Dict[str, Any]:
        """
        Get the most recently active / highest-degree subgraph.
        Used for the default view when no center node is specified.
        """
        G = self._ensure_graph(session_id)
        if not G.number_of_nodes():
            return {"nodes": [], "edges": []}

        # Sort by degree (most connected first)
        degree_sorted = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)
        selected = degree_sorted[:max_nodes]
        return self._subgraph_to_vis(G, selected)

    async def search_nodes(
        self,
        session_id: str,
        keyword: str,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Fuzzy search nodes by label. Returns list of {id, label, node_type, degree}.
        """
        G = self._ensure_graph(session_id)
        keyword_lower = keyword.lower().strip()
        if not keyword_lower:
            return []

        results = []
        for nid, attrs in G.nodes(data=True):
            label = attrs.get("label", nid)
            if keyword_lower in label.lower() or keyword_lower in nid:
                results.append({
                    "id": nid,
                    "label": label,
                    "node_type": attrs.get("node_type", "Entity"),
                    "degree": G.degree(nid),
                })
        # Sort by degree descending (most connected first)
        results.sort(key=lambda x: x["degree"], reverse=True)
        return results[:limit]

    async def get_stats(self, session_id: str) -> Dict[str, int]:
        """Return basic graph statistics."""
        G = self._ensure_graph(session_id)
        return {
            "node_count": G.number_of_nodes(),
            "edge_count": G.number_of_edges(),
        }

    # ─── Full Graph Data (for frontend) ─────────────────────────────

    async def get_full_graph(
        self,
        session_id: str,
        max_nodes: int = 200,
    ) -> Dict[str, Any]:
        """
        ★ NEW: Return the complete graph (up to max_nodes) in vis-network format.
        Used by /api/graph/data endpoint.
        """
        G = self._ensure_graph(session_id)
        if not G.number_of_nodes():
            return {"nodes": [], "edges": []}

        all_nodes = list(G.nodes())
        if len(all_nodes) > max_nodes:
            # Prioritize highest-degree nodes
            all_nodes = sorted(all_nodes, key=lambda n: G.degree(n), reverse=True)[:max_nodes]

        return self._subgraph_to_vis(G, all_nodes)

    # ─── Associative Memory Retrieval ────────────────────────────────

    async def retrieve_associations(
        self,
        session_id: str,
        keywords: List[str],
        max_hops: int = 2,
        max_results: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Given a list of keywords from the user's message,
        find related concepts via multi-hop graph traversal.
        Returns a list of "association paths" for context injection.

        Example:
          keywords = ["Luna", "喂食"]
          → finds: Luna → Ragdoll Cat → EATS → Fish
          → returns: [{"path": "Luna → IS_A → Ragdoll Cat → EATS → Fish", "relevance": 0.8}]
        """
        G = self._ensure_graph(session_id)
        if not G.number_of_nodes():
            return []

        # Find matching start nodes
        start_nodes = set()
        for kw in keywords:
            kw_lower = kw.lower().strip()
            if not kw_lower:
                continue
            for nid, attrs in G.nodes(data=True):
                label = attrs.get("label", nid).lower()
                if kw_lower in label or label in kw_lower:
                    start_nodes.add(nid)

        if not start_nodes:
            return []

        # BFS from each start node up to max_hops
        associations = []
        visited_paths = set()
        G_undirected = G.to_undirected()

        for start in start_nodes:
            # Get all nodes within max_hops
            reachable = nx.single_source_shortest_path(G_undirected, start, cutoff=max_hops)
            for target, path_nodes in reachable.items():
                if target == start:
                    continue
                if len(path_nodes) < 2:
                    continue

                # Build the path string with relations
                path_parts = []
                for i in range(len(path_nodes) - 1):
                    src, tgt = path_nodes[i], path_nodes[i + 1]
                    src_label = G.nodes[src].get("label", src)

                    # Check both directions for the edge
                    if G.has_edge(src, tgt):
                        rel = G[src][tgt].get("relation", "RELATED")
                    elif G.has_edge(tgt, src):
                        rel = G[tgt][src].get("relation", "RELATED")
                    else:
                        rel = "RELATED"

                    if i == 0:
                        path_parts.append(src_label)
                    path_parts.append(f"--[{rel}]-->")
                    path_parts.append(G.nodes[tgt].get("label", tgt))

                path_str = " ".join(path_parts)
                if path_str in visited_paths:
                    continue
                visited_paths.add(path_str)

                # Relevance: shorter paths = higher relevance
                relevance = 1.0 / len(path_nodes)
                associations.append({
                    "path": path_str,
                    "hops": len(path_nodes) - 1,
                    "start": G.nodes[start].get("label", start),
                    "end": G.nodes[target].get("label", target),
                    "relevance": round(relevance, 2),
                })

        # Sort by relevance (shorter paths first)
        associations.sort(key=lambda x: (-x["relevance"], x["hops"]))
        return associations[:max_results]

    async def build_graph_context_prompt(
        self,
        session_id: str,
        user_keywords: List[str],
    ) -> str:
        """
        Build a context string from graph associations for injection into
        the reply model's system prompt.
        Returns empty string if no relevant associations found.
        """
        associations = await self.retrieve_associations(
            session_id, user_keywords, max_hops=2, max_results=5
        )
        if not associations:
            return ""

        lines = ["【知识图谱关联记忆】\n以下是与当前话题相关的知识关联，请在回复时参考："]
        for assoc in associations:
            lines.append(f"  • {assoc['path']}")
        return "\n".join(lines)

    # ─── Cleanup ─────────────────────────────────────────────────────

    async def delete_session_graph(self, session_id: str):
        """Delete graph data for a session (both in-memory and on disk)."""
        async with self._lock:
            self._graphs.pop(session_id, None)
            self._dirty.discard(session_id)
            path = _graph_path(session_id)
            if path.exists():
                path.unlink()
                logger.info(f"Deleted graph file for session: {session_id}")

    async def clear_graph(self, session_id: str):
        """Clear all nodes/edges but keep the session graph object."""
        async with self._lock:
            G = self._ensure_graph(session_id)
            G.clear()
            self._dirty.add(session_id)
            await self.save(session_id)
            logger.info(f"Cleared graph for session: {session_id}")

    # ─── Visualization Helpers ───────────────────────────────────────

    def _subgraph_to_vis(
        self,
        G: nx.DiGraph,
        node_ids: List[str],
        center_id: str = "",
    ) -> Dict[str, Any]:
        """
        ★ Convert a subset of the graph to vis-network compatible format.
        Returns {nodes: [...], edges: [...]}.

        CRITICAL: All `id`, `from`, `to` fields are guaranteed lowercase
                  and consistent with each other.
        """
        node_set = set(node_ids)

        # Node type → color mapping
        type_colors = {
            "Person":   {"background": "#6C5CE7", "border": "#A29BFE"},
            "Animal":   {"background": "#00B894", "border": "#55EFC4"},
            "Food":     {"background": "#E17055", "border": "#FAB1A0"},
            "Place":    {"background": "#0984E3", "border": "#74B9FF"},
            "Object":   {"background": "#FDCB6E", "border": "#FFEAA7"},
            "Concept":  {"background": "#E84393", "border": "#FD79A8"},
            "Event":    {"background": "#00CEC9", "border": "#81ECEC"},
            "Entity":   {"background": "#636E72", "border": "#B2BEC3"},
        }

        # ★ FIX: Determine group from node_type for vis-network grouping
        nodes = []
        for nid in node_ids:
            if nid not in G:
                continue
            attrs = G.nodes[nid]
            label = attrs.get("label", nid)
            node_type = attrs.get("node_type", "Entity")
            colors = type_colors.get(node_type, type_colors["Entity"])

            # ★ FIX: Ensure id is always lowercase (defensive)
            clean_id = nid.lower().strip()

            node_data = {
                "id": clean_id,
                "label": label,
                "group": node_type.lower(),   # ★ vis-network group field
                "title": f"[{node_type}] {label}\nDegree: {G.degree(nid)}",
                "node_type": node_type,
                "color": colors,
                "font": {"color": "#FFFFFF", "size": 13},
                "size": 18 + min(G.degree(nid) * 2, 20),
            }
            if clean_id == center_id:
                node_data["borderWidth"] = 3
                node_data["size"] = 30

            nodes.append(node_data)

        edges = []
        edge_set = set()
        for u, v, edata in G.edges(data=True):
            if u in node_set and v in node_set:
                # ★ FIX: Ensure from/to are always lowercase, matching node ids
                clean_u = u.lower().strip()
                clean_v = v.lower().strip()
                edge_key = f"{clean_u}|{clean_v}"
                if edge_key in edge_set:
                    continue
                edge_set.add(edge_key)
                relation = edata.get("relation", "RELATED")
                edges.append({
                    "from": clean_u,
                    "to": clean_v,
                    "label": relation,
                    "title": f"{relation} (w={edata.get('weight', 1.0):.1f})",
                    "arrows": "to",
                    "font": {"size": 10, "color": "#B2BEC3", "strokeWidth": 0},
                    "color": {"color": "#636E72", "highlight": "#DFE6E9"},
                    "width": max(1, min(edata.get("weight", 1.0), 4)),
                })

        return {"nodes": nodes, "edges": edges}
    
    # ─── ★ GraphRAG: Entity Matching in Text (NEW) ──────────────────

    def find_entities_in_text(
        self,
        session_id: str,
        text: str,
        min_label_len: int = 2,
    ) -> List[str]:
        """
        ★ NEW: Scan graph nodes and return IDs of any whose label
        appears in the given text. Used by GraphRAG to bridge
        vector-retrieved memories to the knowledge graph.
        
        Returns list of matched node IDs (lowercase).
        """
        G = self._ensure_graph(session_id)
        if not G.number_of_nodes():
            return []

        text_lower = text.lower()
        matched = []
        for nid, attrs in G.nodes(data=True):
            label = attrs.get("label", nid)
            if len(label) < min_label_len:
                continue
            if label.lower() in text_lower:
                matched.append(nid)
        return matched

    async def expand_entities(
        self,
        session_id: str,
        entity_ids: List[str],
        max_hops: int = 1,
        max_results: int = 8,
    ) -> List[Dict[str, str]]:
        """
        ★ NEW: Given a list of entity node IDs, expand their 1-hop
        neighborhood and return relationship triples.
        
        Returns: [{"from": "Luna", "relation": "IS_A", "to": "布偶猫"}, ...]
        """
        G = self._ensure_graph(session_id)
        if not G.number_of_nodes():
            return []

        associations = []
        seen = set()

        for eid in entity_ids:
            if eid not in G:
                continue

            # Outgoing edges
            for neighbor in G.successors(eid):
                key = f"{eid}|{neighbor}"
                if key in seen:
                    continue
                seen.add(key)
                edata = G[eid][neighbor]
                associations.append({
                    "from": G.nodes[eid].get("label", eid),
                    "relation": edata.get("relation", "RELATED"),
                    "to": G.nodes[neighbor].get("label", neighbor),
                })

            # Incoming edges
            for pred in G.predecessors(eid):
                key = f"{pred}|{eid}"
                if key in seen:
                    continue
                seen.add(key)
                edata = G[pred][eid]
                associations.append({
                    "from": G.nodes[pred].get("label", pred),
                    "relation": edata.get("relation", "RELATED"),
                    "to": G.nodes[eid].get("label", eid),
                })

            # 2nd hop if max_hops > 1
            if max_hops > 1:
                hop1_neighbors = (list(G.successors(eid))
                                  + list(G.predecessors(eid)))
                for n1 in hop1_neighbors:
                    for n2 in G.successors(n1):
                        if n2 == eid:
                            continue
                        key = f"{n1}|{n2}"
                        if key in seen:
                            continue
                        seen.add(key)
                        edata = G[n1][n2]
                        associations.append({
                            "from": G.nodes[n1].get("label", n1),
                            "relation": edata.get("relation", "RELATED"),
                            "to": G.nodes[n2].get("label", n2),
                        })

        return associations[:max_results]

    async def build_graphrag_context(
        self,
        session_id: str,
        text: str,
        max_hops: int = 1,
        max_results: int = 8,
        min_label_len: int = 2,
    ) -> str:
        """
        ★ NEW: One-call convenience method for GraphRAG.
        Finds entities in text → expands neighborhoods → formats as prompt.
        """
        entity_ids = self.find_entities_in_text(session_id, text, min_label_len)
        if not entity_ids:
            return ""

        assocs = await self.expand_entities(
            session_id, entity_ids, max_hops, max_results)
        if not assocs:
            return ""

        lines = ["【GraphRAG 融合记忆 — 向量检索 + 图谱关联】",
                 "以下事实来自知识图谱，与当前记忆检索结果相关："]
        for a in assocs:
            lines.append(f"  • {a['from']} --[{a['relation']}]--> {a['to']}")
        return "\n".join(lines)
from langgraph.graph import StateGraph, END

from trendsonar.config import has_feature
from trendsonar.state import WatchState
from trendsonar.nodes.collect import make_collect_node
from trendsonar.nodes.clean import make_clean_node
from trendsonar.nodes.analyse import make_analyse_node
from trendsonar.nodes.send import make_send_node
from trendsonar.nodes.accounts import make_accounts_node
from trendsonar.nodes.regulatory import make_regulatory_node


def build_graph(profile: dict):
    """
    Build the LangGraph graph for a given profile (v2, lot 1 — docs/v2-plan.md).

        collect → clean → analyse → [regulatory] → [accounts] → send

    - collect: RSS feeds (+ SearXNG search if enabled), entries published inside the window;
    - clean: downloads and reads each new article once (cache in the database), statuses,
      exact duplicates; loads the week's articles read in full from the database;
    - analyse: one summary, theses and themes per article (the newsletter);
    - regulatory (feature): the verified calendar — kept in place for the digest of lot 3;
    - accounts (feature): signals on followed companies, from the collected entries;
    - send: email (or file) with the full report attached, archive, `last_sent`.

    Lots 2-3 slot in `similar` after analyse, then `digest` and `check` after regulatory.
    No audit node in this lot: there is no digest yet for it to cross-examine — it comes
    back with the digest in lot 3 (settings.yaml > audit.enabled is ignored until then).

    The v1 nodes (dedup, read, filter, trends, trend_digest, grounding) are no longer
    plugged in; their modules stay on disk until the cleanup lot.

    The graph is strictly linear: no conditional exit. Even with nothing collected, the run
    goes to `send`: the email always explains itself.
    """
    graph = StateGraph(WatchState)

    graph.add_node("collect", make_collect_node(profile))
    graph.add_node("clean", make_clean_node(profile))
    graph.add_node("analyse", make_analyse_node(profile))
    graph.add_node("send", make_send_node(profile))

    graph.set_entry_point("collect")
    graph.add_edge("collect", "clean")
    graph.add_edge("clean", "analyse")
    last = "analyse"

    if has_feature(profile, "regulatory"):
        # Deterministic, no LLM — the dates come from the official texts, see
        # src/trendsonar/nodes/regulatory.py and the profile's regulatory_calendar.yaml.
        graph.add_node("regulatory", make_regulatory_node(profile))
        graph.add_edge(last, "regulatory")
        last = "regulatory"

    # The accounts node (feature `accounts`) matches the collected entries against the
    # accounts of accounts.yaml (fundraising, acquisition, appointment…). Deterministic, no
    # LLM. The feature is declared rather than deduced from the presence of the file: an
    # accounts.yaml deleted by mistake must produce an alert at run time.
    if has_feature(profile, "accounts"):
        graph.add_node("accounts", make_accounts_node(profile))
        graph.add_edge(last, "accounts")
        last = "accounts"

    graph.add_edge(last, "send")
    graph.add_edge("send", END)

    return graph.compile()

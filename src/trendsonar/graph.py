from langgraph.graph import StateGraph, END

from trendsonar.config import has_feature
from trendsonar.state import WatchState
from trendsonar.nodes.collect import make_collect_node
from trendsonar.nodes.clean import make_clean_node
from trendsonar.nodes.analyse import make_analyse_node
from trendsonar.nodes.similar import make_similar_node
from trendsonar.nodes.digest import make_digest_node
from trendsonar.nodes.check import make_check_node
from trendsonar.nodes.audit import make_audit_node
from trendsonar.nodes.render import make_render_node
from trendsonar.nodes.send import make_send_node
from trendsonar.nodes.accounts import make_accounts_node
from trendsonar.nodes.regulatory import make_regulatory_node


def build_graph(profile: dict):
    """
    Build the LangGraph graph for a given profile (v2 — docs/v2-plan.md).

        collect → clean → analyse → similar → [regulatory] → digest → check
                → [accounts] → [audit] → render → send

    - collect: RSS feeds (+ SearXNG search if enabled), entries published inside the window;
    - clean: downloads and reads each new article once (cache in the database), statuses,
      exact duplicates; loads the week's articles read in full from the database;
    - analyse: one summary, theses (with verified quotes) and themes per article, and one
      bge-m3 vector per thesis, stored in the database — the newsletter is made of them;
    - similar: each thesis of the week against every stored thesis, judged by the model;
      trends counted in Python (sites, one article before the window);
    - regulatory (feature): the verified calendar, given to the writer;
    - digest: one call for the trends, or one line without a model call;
    - check: every figure of the digest in the cited article's full text;
    - accounts (feature): signals on followed companies, from the collected entries;
    - audit (settings.yaml > audit.enabled): cross-examination by a frontier model;
    - render: the email and the full step report, from the state;
    - send: email (or file) with the report attached, archive, `last_sent`.

    The graph is strictly linear: no conditional exit. Even with nothing collected, the run
    goes to `send`: the email always explains itself.
    """
    graph = StateGraph(WatchState)

    graph.add_node("collect", make_collect_node(profile))
    graph.add_node("clean", make_clean_node(profile))
    graph.add_node("analyse", make_analyse_node(profile))
    graph.add_node("similar", make_similar_node(profile))
    graph.set_entry_point("collect")
    graph.add_edge("collect", "clean")
    graph.add_edge("clean", "analyse")
    graph.add_edge("analyse", "similar")
    last = "similar"

    def chain(name: str, node) -> None:
        nonlocal last
        graph.add_node(name, node)
        graph.add_edge(last, name)
        last = name

    if has_feature(profile, "regulatory"):
        # Deterministic, no LLM — the dates come from the official texts, see
        # src/trendsonar/nodes/regulatory.py and the profile's regulatory_calendar.yaml.
        # Before the digest: the writer receives the calendar.
        chain("regulatory", make_regulatory_node(profile))

    chain("digest", make_digest_node(profile))
    chain("check", make_check_node(profile))

    # The accounts node (feature `accounts`) matches the collected entries against the
    # accounts of accounts.yaml (fundraising, acquisition, appointment…). Deterministic, no
    # LLM. The feature is declared rather than deduced from the presence of the file: an
    # accounts.yaml deleted by mistake must produce an alert at run time.
    if has_feature(profile, "accounts"):
        chain("accounts", make_accounts_node(profile))

    # The audit is a switch (settings.yaml > audit.enabled): absent from the graph when off.
    if (profile["settings"].get("audit") or {}).get("enabled"):
        chain("audit", make_audit_node(profile))

    chain("render", make_render_node(profile))
    chain("send", make_send_node(profile))
    graph.add_edge("send", END)

    return graph.compile()

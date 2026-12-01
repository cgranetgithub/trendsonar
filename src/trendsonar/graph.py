from langgraph.graph import StateGraph, END

from trendsonar.config import has_feature
from trendsonar.state import WatchState
from trendsonar.nodes.collect import make_collect_node
from trendsonar.nodes.dedup import make_dedup_node
from trendsonar.nodes.filter import make_filter_node
from trendsonar.nodes.synthesize import make_synthesize_node
from trendsonar.nodes.send import make_send_node
from trendsonar.nodes.audit import make_audit_node
from trendsonar.nodes.grounding import make_grounding_node
from trendsonar.nodes.accounts import make_accounts_node
from trendsonar.nodes.regulatory import make_regulatory_node
from trendsonar.nodes.fulltext import make_brief_node, make_read_node
from trendsonar.nodes.trends import make_trends_node
from trendsonar.nodes.trend_digest import make_trend_digest_node


def build_graph(profile: dict):
    """
    Build the LangGraph graph for a given profile.

    Standard pipeline:
        collect → dedup → read → filter → trends → brief → synthesize → grounding → send

    Optional stages, switched on by the profile's `features` (profile.yaml) or by settings:
        … → read → filter → trends → [regulatory] → brief → synthesize → grounding → [accounts] → [audit] → send

    - read: every new article is downloaded and read in full BEFORE the filter, which scores
      it on its text; a text under pipeline.min_article_chars does not go on (2026-11-30);

    - regulatory (feature): the verified calendar precedes the synthesis, which needs it
      for its prompt;
    - accounts (feature): signals on followed companies, after grounding;
    - audit (settings.yaml > audit.enabled): review by a frontier model, last before send.

    The other two features (model_rankings, machine_inventory) are not nodes: they change
    what the synthesize node puts in its prompt.

    The graph is strictly linear: no conditional exit. Even if dedup or filter leave no
    article, we go all the way to synthesize, which works on the accumulated corpus and
    decides for itself whether it has enough material.
    """
    graph = StateGraph(WatchState)

    # Add the nodes common to all profiles
    graph.add_node("collect", make_collect_node(profile))
    graph.add_node("dedup", make_dedup_node(profile))
    graph.add_node("filter", make_filter_node(profile))
    # Feature `trends` (2026-12-01): the digest is written one section per signal counted
    # by the trends node, from the full texts behind it (trend_digest), instead of the
    # brief + synthesize pair over a 50-article selection. Same output contract.
    writer = "trend_digest" if has_feature(profile, "trends") else "synthesize"
    if writer == "trend_digest":
        graph.add_node("trend_digest", make_trend_digest_node(profile))
    else:
        graph.add_node("synthesize", make_synthesize_node(profile))
    graph.add_node("send", make_send_node(profile))

    # Pipeline: always up to synthesize, even with few articles today.
    # The synthesis loads the corpus of the last N days — it handles the "not enough
    # material" case itself rather than short-circuiting here.
    graph.set_entry_point("collect")
    graph.add_edge("collect", "dedup")

    # The read node opens every new article before it is judged: the filter used to score on
    # the title and 300 characters of RSS summary, and titles are written to be clicked.
    # Articles too short to be articles stop here. See make_read_node in nodes/fulltext.py.
    graph.add_node("read", make_read_node(profile))
    graph.add_edge("dedup", "read")
    graph.add_edge("read", "filter")

    # The brief node (the `fulltext` node until 2026-11-30, which also downloaded the
    # selection) writes the extractive brief of each article synthesize is going to receive,
    # right before it: without briefs, the synthesis only saw 250 characters of RSS summary
    # per article (measured on 2026-10-15). See make_brief_node in nodes/fulltext.py.
    if writer == "synthesize":
        graph.add_node("brief", make_brief_node(profile))
        graph.add_edge("brief", "synthesize")
    after_trends = "brief" if writer == "synthesize" else "trend_digest"

    # The trends node counts independent sources per theme and family, week by week, and
    # passes the week's signals on (state["trends"]). Pure Python, instant, never fatal.
    # See trendsonar/trends.py.
    graph.add_node("trends", make_trends_node(profile))
    graph.add_edge("filter", "trends")

    if has_feature(profile, "regulatory"):
        # Slot the regulatory calendar in between trends and brief.
        # Deterministic, no LLM — the dates come from the official texts, see
        # src/trendsonar/nodes/regulatory.py and the profile's regulatory_calendar.yaml.
        graph.add_node("regulatory", make_regulatory_node(profile))
        graph.add_edge("trends", "regulatory")
        graph.add_edge("regulatory", after_trends)
    else:
        # For the other profiles: trends → brief (or trend_digest) directly
        graph.add_edge("trends", after_trends)

    # The grounding node checks that the trend claims are backed by enough INDEPENDENT
    # sources. Always active: deterministic, local, instant, free.
    # It is the safety net of the doctrine "underlying trends, not news tracking".
    graph.add_node("grounding", make_grounding_node(profile))
    graph.add_edge(writer, "grounding")
    last = "grounding"  # last node before [audit] → send

    # The accounts node (feature `accounts`) matches the new articles against the accounts
    # of accounts.yaml (fundraising, acquisition, appointment…) and adds a box of signals
    # under the digest. Deterministic, no LLM. The feature is declared rather than deduced
    # from the presence of the file: an accounts.yaml deleted by mistake must produce an
    # alert at run time, not make the block vanish silently.
    if has_feature(profile, "accounts"):
        graph.add_node("accounts", make_accounts_node(profile))
        graph.add_edge(last, "accounts")
        last = "accounts"

    # The audit node has the digest reviewed by a frontier model. It is only present in the
    # graph if settings.yaml > audit.enabled is true: the default pipeline depends on no
    # external service, and produces exactly the same digest without it.
    if profile["settings"].get("audit", {}).get("enabled"):
        graph.add_node("audit", make_audit_node(profile))
        graph.add_edge(last, "audit")
        graph.add_edge("audit", "send")
    else:
        graph.add_edge(last, "send")
    graph.add_edge("send", END)

    return graph.compile()

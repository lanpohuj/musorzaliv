"""Optional VOD discovery from publicly available, viewer-made Twitch clips."""
import logging
import json

import httpx
from yt_dlp import YoutubeDL
from yt_dlp.extractor.twitch import TwitchBaseIE


def seeds(edges, vod, duration):
    result = []
    seen = set()
    for clip in sorted((e["node"] for e in edges), key=lambda c: c.get("viewCount") or 0, reverse=True):
        if (clip.get("video") or {}).get("id") != vod:
            continue
        offset = clip.get("videoOffsetSeconds")
        length = clip.get("durationSeconds")
        if not isinstance(offset, (int, float)) or not length or offset <= 0:
            continue
        # Twitch's web GraphQL offset marks the END of a viewer-created cut.
        start, end = max(0, offset-length), min(duration, offset)
        if end-start < 3:
            continue
        identity = clip.get("id") or (start, end, clip.get("title"))
        if identity in seen:
            continue
        seen.add(identity)
        result.append(dict(start=start, peak=(start+end)/2, end=end, kind="reaction",
                           title=clip["title"], audience_views=clip["viewCount"],
                           evidence="Viewer-marked interval. The midpoint is only a search hint. "
                                    "Find the actual opening and payoff in the supplied footage."))
    return result


def viewer_moments(vod, duration):
    if not vod:
        return []
    fields = "edges{node{id title viewCount videoOffsetSeconds durationSeconds video{id}}}"
    edges = []
    try:
        with YoutubeDL({"quiet": True}) as dl, httpx.Client(timeout=8, headers={
                "Client-ID": TwitchBaseIE(dl)._CLIENT_ID}) as client:
            def query(document, variables):
                response = client.post("https://gql.twitch.tv/gql", json={"query": document, "variables": variables})
                response.raise_for_status()
                return response.json()["data"]
            fields_with_cursor = fields.replace("edges{node", "edges{cursor node")
            after = ""
            fetched = set()
            while True:
                info = query("query($id:ID!){video(id:$id){owner{login} clips(first:100" + after +
                             "){" + fields_with_cursor + "}}}", {"id": vod})
                video = info["video"]
                page = video["clips"]["edges"]
                edges.extend(page)
                if len(page) < 100:
                    break
                cursor = page[-1].get("cursor")
                if not cursor or cursor in fetched:
                    break
                fetched.add(cursor)
                after = ",after:" + json.dumps(cursor)
            for period in ["LAST_WEEK", "LAST_MONTH", "ALL_TIME"]:
                data = query("query($login:String!){user(login:$login){clips(first:100,criteria:{period:" +
                             period + "}){" + fields + "}}}", {"login": video["owner"]["login"]})
                ranked = data["user"]["clips"]["edges"]
                edges.extend(ranked)
    except (httpx.HTTPError, KeyError, TypeError, ValueError, AttributeError):
        logging.getLogger(__name__).info("Twitch viewer clips unavailable for VOD %s", vod)
    return seeds(edges, vod, duration)

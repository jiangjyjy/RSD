"""Query the CryoET Data Portal GraphQL API."""
import json, sys, urllib.request

URL = "https://graphql.cryoetdataportal.czscience.com/graphql"


def q(query, variables=None):
    r = urllib.request.Request(URL, json.dumps({"query": query, "variables": variables or {}}).encode(),
                               {"Content-Type": "application/json", "User-Agent": "python"})
    j = json.load(urllib.request.urlopen(r, timeout=120))
    if "errors" in j: print(j["errors"], file=sys.stderr)
    return j.get("data")

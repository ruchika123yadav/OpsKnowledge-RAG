import json
from pathlib import Path
from .main import ROOT,index
def evaluate():
    cases=json.loads((ROOT/"data/eval.json").read_text())
    result=[]
    for item in cases:
        hits=index().search(item["query"])
        ok=(not hits) if item["source"] is None else item["source"] in [x["source"] for x in hits]
        result.append({"query":item["query"],"expected":item["source"],"found":[x["source"] for x in hits],"pass":ok})
    return {"correct":sum(x["pass"] for x in result),"total":len(result),"cases":result}
if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2))

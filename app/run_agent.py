import argparse
import json
from pathlib import Path

from agent import PhysicsPaperAgent

def main():
    parser = argparse.ArgumentParser(description="Physics arXiv Agent")
    parser.add_argument("mode", choices=["qa", "overview", "recommend"], help="Agent mode")
    parser.add_argument("query", help="Question or topic")
    parser.add_argument("--kb", dest="kb", default="kb/hep-th.jsonl", help="KB JSONL path")
    args = parser.parse_args()

    agent = PhysicsPaperAgent(kb_path=args.kb)

    if args.mode == "qa":
        out = agent.answer_question(args.query)
    elif args.mode == "overview":
        out = agent.research_overview(args.query)
    else:
        out = agent.recommend_future_research(args.query)

    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

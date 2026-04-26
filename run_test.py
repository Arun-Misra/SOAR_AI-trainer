"""Quick local test — runs trained and untrained agents on all tasks."""
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
import inference

inference.USE_LOCAL_SERVER = True


async def main():
    print("=" * 60)
    print("TRAINED AGENT")
    print("=" * 60)
    inference.AGENT_MODE = "trained"
    for task in ["easy", "medium", "hard"]:
        await inference.run_episode(None, task)

    print()
    print("=" * 60)
    print("UNTRAINED AGENT (random)")
    print("=" * 60)
    inference.AGENT_MODE = "untrained"
    for task in ["easy", "medium", "hard"]:
        await inference.run_episode(None, task)


if __name__ == "__main__":
    asyncio.run(main())

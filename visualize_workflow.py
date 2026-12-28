"""Export the compiled LangGraph as a Mermaid diagram."""

from pathlib import Path

from workflow import build_workflow


def main() -> None:
    graph = build_workflow()
    mermaid = graph.get_graph().draw_mermaid()
    output_path = Path(__file__).resolve().parent / "workflow_diagram.mmd"
    output_path.write_text(mermaid, encoding="utf-8")
    print("Workflow diagram generated successfully.")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()

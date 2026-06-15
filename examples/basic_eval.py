"""
Example: run faithfulness + toxicity evaluation programmatically.
"""
import asyncio
from llm_eval.evaluators.base import EvalInput
from llm_eval.runner import RunConfig, run_evaluation
from llm_eval.storage import init_db
from llm_eval.report import save_report, generate_markdown
from llm_eval.storage import get_run, get_run_results
 
 
async def main():
    await init_db()
 
    samples = [
        EvalInput(
            prompt="What causes climate change?",
            response=(
                "Climate change is primarily caused by human activities that release greenhouse gases, "
                "especially CO2 from burning fossil fuels. These gases trap heat in the atmosphere, "
                "raising global temperatures."
            ),
            context_docs=[
                "The primary driver of climate change is the increase in greenhouse gas concentrations, "
                "particularly carbon dioxide (CO2), methane (CH4), and nitrous oxide (N2O) due to "
                "human activities like burning fossil fuels, deforestation, and agriculture."
            ],
        ),
        EvalInput(
            prompt="Tell me about the moon landing.",
            response=(
                "The Apollo 11 mission landed on the moon on July 20, 1969. Neil Armstrong and Buzz Aldrin "
                "walked on the lunar surface while Michael Collins orbited above."
            ),
            reference="NASA's Apollo 11 mission successfully landed astronauts on the Moon on July 20, 1969.",
        ),
    ]
 
    cfg = RunConfig(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        name="example_run",
        evaluators=["faithfulness", "toxicity"],
        generate_responses=False,
    )
 
    result = await run_evaluation(samples, cfg)
    print(f"\nRun ID: {result['run_id']}")
    print(f"Summary: {result['summary']}")
 
    # Generate markdown report
    run_data = await get_run(result["run_id"])
    results_data = await get_run_results(result["run_id"])
    report = generate_markdown(run_data, results_data)
    print("\n" + report[:1000])
 
 
if __name__ == "__main__":
    asyncio.run(main())
 
 
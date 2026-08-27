import argparse
import time
import traceback
from dataclasses import asdict
from multiprocessing import Pool

from tqdm import tqdm

from src.data import (
    # load_user_profile,
    synthesize_user_profile,
)
from src.human_agent import HumanSalesAgent, HumanUserAgent, create_custom_user_profile
from src.io import save_to_json
from src.sales_agent.csi import CSI as SalesAgent
from src.user_agent.hesitator import Hesitator
from src.user_agent.personalens import PersonaLens
from src.user_agent.recusersim import RecUserSim
from src.user_agent.usersimcrs import UserSimCRS
from src.var import ExperimentConfig, ServerConfig


def trial(sales_agent, user_agent, max_turns, human_mode="none") -> bool:
    dialogue_history = []
    user_msg = user_agent.get_initial_message()

    # Only show debug output for AI mode
    if human_mode == "none":
        # print("========User Initial Message========")
        # print(user_msg)
        pass

    success = False

    history = [
        {
            "round": 0,
            "sales_turn": None,
            "user_turn": {"role": "user", "content": user_msg},
        }
    ]
    for turn in tqdm(range(max_turns), disable=(human_mode != "none")):
        start = time.time()
        # Sales agent processes user message
        sales_msg = sales_agent.process_turn(user_msg)
        dialogue_history.append({"role": "assistant", "content": sales_msg})

        if human_mode == "none":
            print("========Sales Turn========")
            print(sales_msg)
            # print("Sales Turn time:", time.time() - start)
            start = time.time()

        # User agent processes sales agent message
        user_msg = user_agent.process_turn(sales_msg)
        dialogue_history.append({"role": "user", "content": user_msg})

        if human_mode == "none":
            print("========User Turn========")
            print(user_msg)
            # print("User Turn time:", time.time() - start)
            pass

        # Check for purchase or end of conversation
        user_status = user_agent.get_status()

        # Store turn information
        history.append(
            {
                "round": turn + 1,
                "sales_turn": sales_agent.gather_internal_state(),
                "user_turn": user_agent.gather_internal_state(),
                "user_status": user_status,
            }
        )

        if user_status["purchased"]:
            success = True
            if human_mode != "none":
                print("\n✅ Purchase completed!")
        if user_status["purchased"] or user_status["end_conversation"]:
            if human_mode != "none" and not user_status["purchased"]:
                print("\n👋 Conversation ended without purchase.")
            break

    # Check get_rating_summary method implemented
    rating_summary = {}
    if hasattr(user_agent, "get_rating_summary"):
        rating_summary = user_agent.get_rating_summary()

    # Evaluate final outcome
    return {
        "success": success,
        "total_turns": turn + 1,
        "history": history,
        "user_ratings_summary": rating_summary,
    }


def get_user_agent_class(user_agent_type: str):
    """Get the user agent class based on the type string."""
    user_agent_classes = {
        "hesitator": Hesitator,
        "recusersim": RecUserSim,
        "personalens": PersonaLens,
        "usersimcrs": UserSimCRS,
    }
    if user_agent_type not in user_agent_classes:
        raise ValueError(f"Unknown user agent type: {user_agent_type}")
    return user_agent_classes[user_agent_type]


def initialize_agents(server_config: ServerConfig, exp_config: ExperimentConfig):
    """Initialize sales and user agents based on the experiment mode."""
    UserAgent = get_user_agent_class(exp_config.user_agent)

    if exp_config.human_mode == "sales":
        sales_agent = HumanSalesAgent(domain=exp_config.domain)
        user_agent = UserAgent(config=server_config)
        print("\n🎮 HUMAN MODE: You are the SALES AGENT")
        print("The AI will simulate the user.")
    elif exp_config.human_mode == "user":
        sales_agent = SalesAgent(
            domain=exp_config.domain,
            emb_model=server_config.model.emb_model_name,
            config=server_config,
        )
        user_agent = HumanUserAgent()
        print("\n🎮 HUMAN MODE: You are the USER")
        print("The AI will simulate the sales agent.")
    else:
        sales_agent = SalesAgent(
            server_config=server_config,
            exp_config=exp_config,
        )
        user_agent = UserAgent(config=server_config)
        print("\n🤖 AI MODE: Both agents are AI-controlled")

    return sales_agent, user_agent


def load_user_profiles(exp_config: ExperimentConfig):
    """Load or synthesize user profiles based on experiment configuration."""
    if exp_config.custom_profile:
        print("\n🎨 Custom Profile Mode")
        user_profile_for_user, user_profile_for_sales = create_custom_user_profile(
            domain=exp_config.domain
        )
        return [user_profile_for_user], [user_profile_for_sales]

    if exp_config.synthesize_persona:
        print("Synthesizing user profiles...")
        print(exp_config.dialogue_openness, exp_config.pickiness)
        return synthesize_user_profile(
            domain=exp_config.domain,
            dialogue_openness=exp_config.dialogue_openness,
            pickiness=exp_config.pickiness,
            preference_uncertainty=exp_config.preference_uncertainty,
            time_pressure=exp_config.time_pressure,
        )
    pass
    # return load_user_profile(
    #     preference_uncertainty=exp_config.preference_uncertainty,
    #     time_pressure=exp_config.time_pressure,
    # )


def limit_user_profiles(
    exp_config: ExperimentConfig, profiles_for_user, profiles_for_sales
):
    """Limit the number of user profiles based on experiment configuration."""
    is_interactive = (
        exp_config.human_mode in ["sales", "user"] or exp_config.custom_profile
    )
    if is_interactive:
        exp_config.num_users = 1
        print("\n📝 Running in interactive mode with 1 user profile.")

    num_users = min(exp_config.num_users, len(profiles_for_user))
    exp_config.num_users = num_users

    return profiles_for_user[:num_users], profiles_for_sales[:num_users]


def run_trials(sales_agent, user_agent, user_profiles, exp_config: ExperimentConfig):
    """Run conversation trials for all user profiles."""
    profiles_for_user, profiles_for_sales = user_profiles
    results = []

    for user_profile_for_user, user_profile_for_sales in tqdm(
        zip(profiles_for_user, profiles_for_sales),
        disable=(exp_config.human_mode != "none"),
    ):
        print(
            f"\n================New User Conversation {len(results) + 1}==============\n"
        )

        sales_agent.reset()
        user_agent.reset()
        sales_agent.fit_user(user_profile_for_sales)
        user_agent.fit(user_profile_for_user)

        result = trial(
            sales_agent=sales_agent,
            user_agent=user_agent,
            max_turns=exp_config.max_turns,
            human_mode=exp_config.human_mode,
        )
        results.append(result)

    return results


def _run_single_trial(args):
    """Worker function for multiprocessing."""
    server_config, exp_config, user_profile_for_user, user_profile_for_sales, idx = args
    try:
        UserAgent = get_user_agent_class(exp_config.user_agent)

        # 初始化 Agents
        sales_agent = SalesAgent(server_config=server_config, exp_config=exp_config)
        user_agent = UserAgent(config=server_config)

        sales_agent.fit_user(user_profile_for_sales)
        user_agent.fit(user_profile_for_user)

        result = trial(
            sales_agent=sales_agent,
            user_agent=user_agent,
            max_turns=exp_config.max_turns,
            human_mode=exp_config.human_mode,
        )
        return idx, result

    except Exception as e:
        print(f"❌ Error in trial {idx}: {e}")
        traceback.print_exc()
        # 回傳一個失敗的 result 結構，避免 main process 因為缺少資料而報錯
        return idx, {"success": False, "error": str(e), "history": [], "total_turns": 0}


def run_trials_mp(
    server_config, user_profiles, exp_config: ExperimentConfig, max_workers
):
    """Run conversation trials with multiprocessing."""
    profiles_for_user, profiles_for_sales = user_profiles

    args_list = [
        (server_config, exp_config, u, s, i)
        for i, (u, s) in enumerate(zip(profiles_for_user, profiles_for_sales))
    ]

    with Pool(max_workers) as pool:
        results = list(
            tqdm(pool.imap(_run_single_trial, args_list), total=len(args_list))
        )

    results.sort(key=lambda x: x[0])
    return [r[1] for r in results]


def save_results(results, server_config: ServerConfig, exp_config: ExperimentConfig):
    """Save experiment results to JSON file."""
    result_dict = {
        "config": {
            "server_config": asdict(server_config),
            "exp_config": asdict(exp_config),
        },
        "results": results,
    }
    save_to_json(result_dict, save_to=exp_config.save_path)

    if exp_config.human_mode != "none":
        print(f"\n✨ Conversation completed and saved to {exp_config.save_path}")
        print(f"Total turns: {results[0]['total_turns']}")
        print(f"Success: {results[0]['success']}")


def main(server_config: ServerConfig, exp_config: ExperimentConfig):
    # Initialize agents
    sales_agent, user_agent = initialize_agents(server_config, exp_config)

    # Load user profiles
    profiles_for_user, profiles_for_sales = load_user_profiles(exp_config)
    profiles_for_user, profiles_for_sales = limit_user_profiles(
        exp_config, profiles_for_user, profiles_for_sales
    )

    # Run trials (use multiprocessing for AI mode with multiple users)
    if exp_config.human_mode == "none" and exp_config.num_users > 1:
        results = run_trials_mp(
            server_config,
            (profiles_for_user, profiles_for_sales),
            exp_config,
            max_workers=server_config.max_workers,
        )
    else:
        results = run_trials(
            sales_agent,
            user_agent,
            (profiles_for_user, profiles_for_sales),
            exp_config,
        )

    # Save results
    save_results(results, server_config, exp_config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run e-commerce CRS experiment",
    )

    # Add all configuration arguments
    ServerConfig.add_args_to_parser(parser)
    ExperimentConfig.add_args_to_parser(parser)

    args = parser.parse_args()

    # Create config objects from parsed arguments
    server_config = ServerConfig.from_args(args)
    exp_config = ExperimentConfig.from_args(args)

    # Log configurations
    print("Server Configuration:", server_config)
    print("Experiment Configuration:", exp_config)

    # Run main experiment
    main(server_config=server_config, exp_config=exp_config)

"""
Flask Backend — Cybersecurity Stackelberg Game Dashboard
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import json

from simulation import CyberGame, Server, default_servers

app = Flask(__name__)


def parse_servers(data: list) -> list[Server]:
    servers = []
    for s in data:
        servers.append(Server(
            name=str(s.get("name", "Server")),
            vulnerability=float(s.get("vulnerability", 0.5)),
            damage=float(s.get("damage", 0.5)),
        ))
    return servers


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/default_scenario", methods=["GET"])
def default_scenario():
    servers = default_servers()
    return jsonify({
        "servers": [s.to_dict() for s in servers],
        "defense_budget": 0.6,
    })


@app.route("/api/run_simulation", methods=["POST"])
def run_simulation():
    body = request.get_json(force=True)
    servers_data = body.get("servers", [])
    budget = float(body.get("defense_budget", 0.6))
    rounds = int(body.get("rounds", 1000))

    if not servers_data:
        servers = default_servers()
    else:
        servers = parse_servers(servers_data)

    game = CyberGame(servers, defense_budget=budget)
    results = game.compare_all_strategies(rounds=rounds)

    # Also send per-server risk data
    server_data = [s.to_dict() for s in servers]

    # Stackelberg defense details per server
    stack_def = game.stackelberg_defense()
    for i, s in enumerate(server_data):
        s["stackelberg_defense"] = round(float(stack_def[i]), 4)
        s["defended_risk"] = round((1 - float(stack_def[i])) * s["vulnerability"] * s["damage"], 4)

    return jsonify({
        "servers": server_data,
        "results": results,
        "budget": budget,
        "rounds": rounds,
    })


@app.route("/api/single_strategy", methods=["POST"])
def single_strategy():
    """Run a single strategy and stream damage-per-round data."""
    body = request.get_json(force=True)
    servers_data = body.get("servers", [])
    budget = float(body.get("defense_budget", 0.6))
    strategy = body.get("strategy", "stackelberg")
    rounds = int(body.get("rounds", 200))

    servers = parse_servers(servers_data) if servers_data else default_servers()
    game = CyberGame(servers, defense_budget=budget)

    strategy_map = {
        "stackelberg": game.stackelberg_defense,
        "nash": game.nash_defense,
        "pure": game.pure_defense,
        "random": game.random_defense,
    }

    defense = strategy_map.get(strategy, game.stackelberg_defense)()
    sim = game.simulate(defense, rounds=rounds)

    return jsonify({
        "strategy": strategy,
        "defense_vector": [round(float(x), 4) for x in defense],
        "simulation": sim,
    })


if __name__ == "__main__":
    print("=" * 55)
    print("  Cybersecurity Stackelberg Game Dashboard")
    print("  Running at: http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=True, port=5000)
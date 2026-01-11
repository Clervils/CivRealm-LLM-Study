# Copyright (C) 2023  The CivRealm project
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option)
# any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY without even the implied warranty of MERCHANTABILITY
# or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
# for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program.  If not, see <http://www.gnu.org/licenses/>.

import pickle
import warnings
import os
import sys
import datetime
import gymnasium
import civrealm
from agents import BaselineLanguageAgent, AutoGPTAgent, BaseLangAgent, MastabaAgent
from civrealm.freeciv.utils.freeciv_logging import fc_logger
from civrealm.configs import fc_args
from civrealm.envs.freeciv_wrapper.llm_wrapper import LLMWrapper
from agents.utils import print_step, print_action, print_current
from agents import utils

# FIXME: This is a hack to suppress the warning about the gymnasium spaces. Currently Gymnasium does not support hierarchical actions.
warnings.filterwarnings('ignore',
                        message='.*The obs returned by the .* method.*')


class TeeLogger:
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log_file = open(log_file, 'a', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()
        
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
        
    def close(self):
        self.log_file.close()


def main():
    """
    Main

    Main entry of the program.
    Starts a single-player Freeciv game against rule-based AI.
    """
    # Setup logging for full game
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = "logs/fullgame_runs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"fullgame_{timestamp}.log")
    
    tee = TeeLogger(log_file)
    original_stdout = sys.stdout
    sys.stdout = tee
    
    try:
        print("=" * 80)
        print(f"Full Game Run Started: {datetime.datetime.now()}")
        print(f"Log file: {log_file}")
        print("=" * 80)
        print()
        
        env = gymnasium.make('civrealm/FreecivLLM-v0')
        agent = MastabaAgent(
            use_tot_mapper=True,
            use_index_selection=True
        )

        observations, info = env.reset()

        done = False
        step = 0
        total_reward = 0.0
        reward_history = []
        
        while not done:
            try:
                action = agent.act(observations, info)
                observations, reward, terminated, truncated, info = env.step(
                    action)
                done = terminated or truncated

                step += 1
                total_reward += reward
                reward_history.append(reward)
                
                print_step(f'Step: {step}, Turn: {info["turn"]}, ' +
                           f'Reward: {reward:.4f}, Total: {total_reward:.4f}, ' +
                           f'Terminated: {terminated}, Truncated: {truncated}')
            except Exception as e:
                fc_logger.error(repr(e))
                raise e
        
        print("\n" + "=" * 80)
        print("Full Game Completed!")
        print(f"  Total Steps: {step}")
        print(f"  Total Reward: {total_reward:.4f}")
        print(f"  Final Turn: {info.get('turn', 'N/A')}")
        print("=" * 80)
        
        env.close()
        '''
        players, tags, turns, evaluations = env.evaluate_game()
        '''
        env.plot_game_scores()
        game_results = env.get_game_results()
        print('game results:', game_results)
        
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        raise
    finally:
        sys.stdout = original_stdout
        tee.close()
        print(f"\nLog saved to: {log_file}")


if __name__ == '__main__':
    main()

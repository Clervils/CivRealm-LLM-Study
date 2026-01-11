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

import os
import random
import json
import time
import re

import openai
import pinecone

from langchain.chat_models import ChatOpenAI, AzureChatOpenAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationSummaryBufferMemory

from langchain.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Pinecone
from langchain.llms import OpenAI, AzureOpenAI
from langchain.chains.question_answering import load_qa_chain

from civrealm.freeciv.utils.freeciv_logging import fc_logger
from agents.prompt_handlers.base_prompt_handler import BasePromptHandler

from .base_worker import BaseWorker

# Import planning configuration
try:
    from config import USE_TOT_PLANNING
except ImportError:
    USE_TOT_PLANNING = False


# Cache game rules to avoid loading from file every time
_GAME_RULES_CACHE = None

class AzureGPTWorker(BaseWorker):
    """
    This agent uses GPT-3 to generate actions.
    """
    def __init__(self,
                 model: str = 'gpt-4o-mini',
                 prompt_prefix: str = "civ_prompts",
                 **kwargs):
        # assert os.environ['OPENAI_API_TYPE'] in ['azure', 'openai']
        self.prompt_prefix = prompt_prefix
        super().__init__(model, **kwargs)
        
        # ToT path execution state
        self.current_path = None  # List of actions in the planned path
        self.current_path_step = 0  # Current step index (0-based)
        self.current_path_score = 0  # Score of the current path
        
        # Sub-task level planning state
        self.current_subtask = None  # Current sub-task name (e.g., "Find Settlers")
        self.subtask_goal = None  # Sub-task completion condition
        self.subtask_path = None  # Full path to complete sub-task
        self.subtask_step = 0  # Current step in sub-task path
        
        # Cache for skills and planning instructions (to avoid reloading every turn)
        self._cached_task_type = None
        self._cached_unit_type = None
        self._cached_worker_skill = ""  # Cached worker skill content
        self._cached_planning_instructions = ""  # Cached planning instructions template

    def init_prompts(self):
        self.prompt_handler = BasePromptHandler(
            prompt_prefix=self.prompt_prefix)
        self._load_instruction_prompt()
        self._load_task_prompt()

    def init_llm(self):
        # OpenRouter or official OpenAI uses openai Chat API; switch to Azure if needed
        openai.api_type = os.environ["OPENAI_API_TYPE"]
        openai.api_key = os.environ["OPENAI_API_KEY"]
        if openai.api_type == "azure":
            openai.api_version = os.environ["OPENAI_API_VERSION"]
            openai.api_base = os.environ["OPENAI_API_BASE"]
            self.deployment_name = os.environ['DEPLOYMENT_NAME']
            llm = AzureChatOpenAI(openai_api_base=openai.api_base,
                                  openai_api_version=openai.api_version,
                                  openai_api_key=openai.api_key,
                                  openai_api_type=openai.api_type,
                                  deployment_name=self.deployment_name,
                                  temperature=0.7)
            self.chain = load_qa_chain(AzureOpenAI(
                deployment_name=self.deployment_name, model_name=self.model),
                                       chain_type="stuff")
        else:
            # openai/api style (incl. OpenRouter)
            openai.api_version = ""
            openai.api_base = os.environ.get("OPENAI_API_BASE",
                                             "https://api.openai.com/v1")
            llm = ChatOpenAI(temperature=0.7, openai_api_key=openai.api_key)
            self.chain = load_qa_chain(OpenAI(model_name=self.model),
                                       chain_type="stuff")

        self.memory = ConversationSummaryBufferMemory(llm=llm,
                                                      max_token_limit=500)

    def init_index(self):
        pinecone.init(api_key=os.environ["MY_PINECONE_API_KEY"],
                      environment=os.environ["MY_PINECONE_ENV"])
        # print(os.environ)
        self.index = Pinecone.from_existing_index(
            index_name='civrealm-mastaba',
            embedding=OpenAIEmbeddings(model="text-embedding-ada-002"))

    def _load_instruction_prompt(self):
        instruction_prompt = self.prompt_handler.instruction_prompt()
        self.add_user_message_to_dialogue(instruction_prompt)

    def _load_task_prompt(self):
        task_prompt = self.prompt_handler.task_prompt()
        self.add_user_message_to_dialogue(task_prompt)

    def register_all_commands(self):
        self.register_command('manualAndHistorySearch',
                              self.handle_command_manual_and_history_search)
        self.register_command('finalDecision',
                              self.handle_command_final_decision)
        self.register_command('suggestion', self.handle_command_suggestion)

    def handle_command_manual_and_history_search(self, command_input,
                                                 obs_input_prompt,
                                                 current_avail_actions):
        if self.taken_actions_list_needs_update('look_up', 0, 0):
            answer = self.prompt_handler.finish_look_for()
            self.add_user_message_to_dialogue(answer)
            return None, ''

        query = command_input['look_up']
        answer = self.get_answer_from_index(query) + '.\n'
        if random.random() > 0.5:
            answer += self.prompt_handler.finish_look_for()

        self.add_user_message_to_dialogue(answer)
        self.memory.save_context({'assistant': query}, {'user': answer})
        self.taken_actions_list.append('look_up')
        return None, ''

    def handle_command_ask_current_game_information(self, command_input,
                                                    obs_input_prompt,
                                                    current_avail_actions):
        self.taken_actions_list.append('askCurrentGameInformation')
        return None, ''

    def handle_command_suggestion(self, command_input, obs_input_prompt,
                                  current_avail_actions):
        exec_action = command_input["suggestion"]
        return exec_action, ''

    def handle_command_final_decision(self, command_input, obs_input_prompt,
                                      current_avail_actions):
        # Process command from 4-step thinking (no longer using multi-path ToT)
        thoughts = command_input.get('thoughts', {})
        
        # CRITICAL: Check if Advisor's suggestion conflicts with current sub-task
        general_advise = getattr(self, 'general_advise', '')
        if self.current_subtask and general_advise:
            # Check for explicit conflicts (Advisor says "do NOT" or "switch to")
            advise_lower = general_advise.lower()
            subtask_lower = self.current_subtask.lower()
            
            # Check for explicit "switch to" or "do NOT" commands
            if any(phrase in advise_lower for phrase in ['switch to', 'do not', "don't", 'stop', 'cancel']):
                # Check if current sub-task conflicts with Advisor's instruction
                if 'produce' in subtask_lower:
                    # If Advisor says "switch to produce X" or "do NOT produce Y", and current sub-task is "produce Y"
                    if 'settlers' in subtask_lower and ('barracks' in advise_lower or 'granary' in advise_lower or 'library' in advise_lower):
                        # Advisor wants buildings, but sub-task is Settlers - CONFLICT!
                        print(f'[Sub-task] {self.name} CANCELLED: Advisor says "{general_advise}" but sub-task is "{self.current_subtask}" - CONFLICT!', flush=True)
                        self.current_subtask = None
                        self.subtask_goal = None
                        self.subtask_path = None
                        self.subtask_step = 0
                    elif 'warriors' in subtask_lower and ('barracks' in advise_lower or 'do not' in advise_lower):
                        # Advisor wants buildings, but sub-task is Warriors - CONFLICT!
                        print(f'[Sub-task] {self.name} CANCELLED: Advisor says "{general_advise}" but sub-task is "{self.current_subtask}" - CONFLICT!', flush=True)
                        self.current_subtask = None
                        self.subtask_goal = None
                        self.subtask_path = None
                        self.subtask_step = 0
        
        # Extract sub-task information from thoughts (only for non-advisor workers)
        # Advisor should never have subtask information
        is_advisor_worker = (hasattr(self, 'role') and self.role == 'advisor')
        if not is_advisor_worker:
            # Try new format first (goal.subtask and goal.completion_condition)
            goal = thoughts.get('goal', {})
            if isinstance(goal, dict):
                subtask_name = goal.get('subtask', '')
                completion_condition = goal.get('completion_condition', '')
                if subtask_name:
                    # CRITICAL: Check if new sub-task conflicts with Advisor's suggestion
                    if general_advise:
                        advise_lower = general_advise.lower()
                        subtask_lower = subtask_name.lower()
                        
                        # If Advisor explicitly says "switch to produce X" or "do NOT produce Y"
                        if any(phrase in advise_lower for phrase in ['switch to produce', 'do not produce', "don't produce"]):
                            # Check if sub-task contradicts Advisor
                            if 'settlers' in subtask_lower and ('barracks' in advise_lower or 'granary' in advise_lower):
                                # Advisor wants buildings, but sub-task is Settlers - REJECT!
                                print(f'[Sub-task] {self.name} REJECTED: Advisor says "{general_advise}" but sub-task is "{subtask_name}" - CONFLICT! Following Advisor instead.', flush=True)
                                return None, f'ERROR: Sub-task "{subtask_name}" conflicts with Advisor\'s suggestion: "{general_advise}". You must follow Advisor\'s explicit instruction.'
                            elif 'warriors' in subtask_lower and ('barracks' in advise_lower or 'do not' in advise_lower):
                                # Advisor wants buildings, but sub-task is Warriors - REJECT!
                                print(f'[Sub-task] {self.name} REJECTED: Advisor says "{general_advise}" but sub-task is "{subtask_name}" - CONFLICT! Following Advisor instead.', flush=True)
                                return None, f'ERROR: Sub-task "{subtask_name}" conflicts with Advisor\'s suggestion: "{general_advise}". You must follow Advisor\'s explicit instruction.'
                    
                    self.current_subtask = subtask_name.strip()
                    self.subtask_goal = completion_condition.strip() if completion_condition else None
                    print(f'[Sub-task] {self.name} identified: "{self.current_subtask}" (complete when: {self.subtask_goal})', flush=True)
            else:
                # Fallback to old format for backward compatibility
                subtask_info = thoughts.get('subtask', '')
                if subtask_info:
                    # Parse sub-task: "Current sub-task: [name]. Completion condition: [condition]"
                    subtask_match = re.search(r'Current sub-task:\s*([^.]+)', subtask_info, re.IGNORECASE)
                    completion_match = re.search(r'Completion (?:condition|):\s*([^.]+)', subtask_info, re.IGNORECASE)
                    if subtask_match:
                        self.current_subtask = subtask_match.group(1).strip()
                        self.subtask_goal = completion_match.group(1).strip() if completion_match else None
                        print(f'[Sub-task] {self.name} identified: "{self.current_subtask}" (complete when: {self.subtask_goal})', flush=True)
        
        # Extract action from command (4-step thinking returns single action, not multiple paths)
        action_id = command_input.get('action_id')
        action_name = command_input.get('action_name')
        
        # Basic format: action_id + action_name dual validation
        if action_id is not None and action_name is not None:
            # Validate action_id range
            if isinstance(action_id, int) and 1 <= action_id <= len(current_avail_actions):
                expected_action = current_avail_actions[action_id - 1]
                # Validate action_name matches the action at action_id
                if str(action_name).strip().lower() == str(expected_action).strip().lower():
                    exec_action = expected_action
                else:
                    # Robustness: trust action_id (it is grounded to the provided list) and auto-correct action_name.
                    # This avoids noisy retries due to minor formatting slips by the model.
                    exec_action = expected_action
            else:
                print(f'{self.name}: invalid action_id {action_id}, must be 1-{len(current_avail_actions)}, retrying...')
                return None, f'ERROR: action_id must be an integer between 1 and {len(current_avail_actions)}.'
        else:
            # Backward compatibility: old format with only 'action' field
            exec_action = command_input.get('action', '')
            # Try to parse as numeric index
            try:
                idx = int(str(exec_action).strip())
                if 1 <= idx <= len(current_avail_actions):
                    exec_action = current_avail_actions[idx - 1]
            except (ValueError, TypeError):
                pass
        
        lower_avail_actions = [x.lower() for x in current_avail_actions]
        if exec_action.lower() not in lower_avail_actions:
                print(f'{self.name}\'s chosen action "{exec_action}" not in the ' +
                      f'available action list, available actions are ' +
                      f'{current_avail_actions}, retrying...')
                fc_logger.error(
                    f'{self.name}\'s chosen action "{exec_action}"',
                    'not in the available action list, available',
                    f'actions are {current_avail_actions}, retrying...')
                return None, self.prompt_handler.insist_avail_action()

        self.taken_actions_list.append(exec_action)
        
        # Print movement actions
        if exec_action and exec_action.lower().startswith('move'):
            print(f'[Move] {self.name} {exec_action}', flush=True)
        
        # Check if executed action fulfills a coordination request
        blackboard = getattr(self, 'blackboard', None)
        unit_name = getattr(self, 'unit_name', '')
        if blackboard and hasattr(blackboard, 'clear_coordination_request'):
            # Check if this action matches any coordination request
            requests = blackboard.get_coordination_requests(unit_name)
            # Also check generic requests
            unit_type = unit_name.split()[0] if ' ' in unit_name else unit_name
            generic_key = f"{unit_type} (any)"
            generic_requests = blackboard.get_coordination_requests(generic_key)
            
            all_requests = requests + generic_requests
            for req in all_requests:
                if req['action'].lower() in exec_action.lower() or exec_action.lower() in req['action'].lower():
                    blackboard.clear_coordination_request(unit_name, req['action'])
                    blackboard.clear_coordination_request(generic_key, req['action'])
                    fc_logger.info(f'[Coordination] {unit_name} fulfilled coordination request: {req["action"]} (from {req["requester"]})')
        
        # Check if sub-task path execution is complete
        # Note: This check happens after action execution, so we need to check completion in next turn
        # The completion check is done at the start of choose_action_with_tot
        
        # Check if old path execution is complete (backward compatibility)
        if self.current_path and self.current_path_step >= len(self.current_path):
            fc_logger.info(f'[ToT] {self.name} completed path execution ({len(self.current_path)} steps), clearing path')
            self.current_path = None
            self.current_path_step = 0
        
        # Generate/update long-term plan for cities (if producing something)
        unit_name = getattr(self, 'unit_name', '')
        if unit_name.startswith('city ') and exec_action.startswith('produce '):
            city_name = unit_name
            item = exec_action.replace('produce ', '')
            blackboard = getattr(self, 'blackboard', None)
            
            if blackboard and hasattr(blackboard, 'get_city_plan'):
                existing_plan = blackboard.get_city_plan(city_name)
                
                # Extract plan from thoughts if available
                thoughts = command_input.get('thoughts', {})
                plan_text = thoughts.get('plan', '')
                reasoning = thoughts.get('reasoning', '')
                
                if not existing_plan or existing_plan.get('status') != 'active':
                    # No plan: generate new plan
                    # Estimate turns based on task type
                    task_type = getattr(self, 'task_description', '')
                    
                    # Validate plan matches task goal
                    is_valid_plan = True
                    validation_warning = ""
                    
                    if 'wonder' in task_type.lower():
                        # Task requires Wonder - check if item is a wonder
                        wonders = ['Pyramids', 'Eiffel_Tower', 'Colossus', 'Great_Library', 'Hanging_Gardens',
                                  'Lighthouse', 'Statue_of_Liberty', 'J.S._Bach\'s_Cathedral', 'Shakespeare\'s_Theater',
                                  'Copernicus\'_Observatory', 'Darwin\'s_Voyage', 'Isaac_Newton\'s_College',
                                  'Michelangelo\'s_Chapel', 'SETI_Program', 'Apollo_Program', 'United_Nations']
                        if item not in wonders:
                            is_valid_plan = False
                            validation_warning = f"WARNING: Task requires Wonder, but plan is to produce {item} (not a Wonder)!"
                        estimated_turns = 20
                    elif 'infrastructure' in task_type.lower():
                        # Task requires Building - check if item is a building
                        buildings = ['Barracks', 'Granary', 'Temple', 'Library', 'Marketplace', 'Aqueduct',
                                   'City_Walls', 'Palace', 'Courthouse', 'University', 'Cathedral', 'Colosseum']
                        units = ['Settlers', 'Engineers', 'Warriors', 'Phalanx', 'Legion', 'Workers']
                        if item in units:
                            is_valid_plan = False
                            validation_warning = f"WARNING: Task requires Building, but plan is to produce {item} (a Unit)!"
                        estimated_turns = 15
                    else:
                        estimated_turns = 10
                    
                    # Set plan (even if invalid, to track it)
                    blackboard.set_city_plan(city_name, {
                        'goal_item': item,
                        'estimated_turns': estimated_turns,
                        'reason': reasoning or plan_text or f'Produce {item} to achieve task goal',
                        'is_valid': is_valid_plan
                    })
                    
                    if is_valid_plan:
                        fc_logger.info(f'[Plan] {city_name} generated plan: produce {item} for {estimated_turns} turns')
                    else:
                        fc_logger.warning(f'[Plan] {city_name} generated INVALID plan: {validation_warning}')
                elif existing_plan['goal_item'] != item:
                    # Plan exists but action doesn't match: check if should cancel
                    # For now, allow it (might be adjustment), but log warning
                    fc_logger.warning(f'[Plan] {city_name} switching from {existing_plan["goal_item"]} to {item}')

        for move_name in current_avail_actions:
            if move_name[:4] != "move":
                continue
            if self.taken_actions_list_needs_update(move_name, 15, 4):
                return None, self.prompt_handler.insist_various_actions(
                    action=move_name)

        return exec_action, ''

    def query_llm(self, stop=None, temperature=0.7, top_p=0.95):
        fc_logger.debug(f'Querying with dialogue: {self.dialogue}')
        if openai.api_type == 'azure':
            return openai.ChatCompletion.create(deployment_id=self.deployment_name,
                                                model=self.model,
                                                messages=self.dialogue,
                                                request_timeout=60)
        else:
            return openai.ChatCompletion.create(model=self.model,
                                                messages=self.dialogue,
                                                request_timeout=60)

    def generate_command(self, prompt: str):
        self.add_user_message_to_dialogue(prompt +
                                          self.prompt_handler.insist_json())
        self.restrict_dialogue()
        response = self.query_llm()
        self.memory.save_context({'user': prompt},
                                 {'assistant': str(response)})
        return response
    
    def generate_reflection(self, reflection_prompt: str):
        """
        Generate self-reflection from failed trajectories using LLM.
        
        Args:
            reflection_prompt: Prompt containing failed trajectories and instructions
            
        Returns:
            Reflection text generated by LLM
        """
        # Create a temporary dialogue for reflection
        temp_dialogue = [
            {'role': 'user', 'content': reflection_prompt}
        ]
        
        # Query LLM for reflection
        try:
            if openai.api_type == 'azure':
                response = openai.ChatCompletion.create(
                    deployment_id=self.deployment_name,
                    model=self.model,
                    messages=temp_dialogue,
                    request_timeout=60,
                    temperature=0.7
                )
            else:
                response = openai.ChatCompletion.create(
                    model=self.model,
                    messages=temp_dialogue,
                    request_timeout=60,
                    temperature=0.7
                )
            
            reflection = response['choices'][0]['message']['content']
            return reflection
        except Exception as e:
            fc_logger.error(f'Failed to generate reflection: {e}')
            return "Unable to generate reflection due to error."

    def parse_response(self, response):
        content = response['choices'][0]['message']['content']
        start_index = content.find('{')
        end_index = content.rfind('}') + 1
        rlack = content.count("{") - content.count("}")
        if rlack > 0:
            content = content[start_index:end_index] + "}" * rlack
        return json.loads(content)

    def process_command(self, response, obs_input_prompt,
                        current_avail_actions):
        # First try to parse the reponse by the given json format
        fc_logger.debug(f'Processing response: {response}')
        try:
            command_json = self.parse_response(response)
            command_input = command_json['command']['input']
            command_name = command_json['command']['name']
            
            # Extract thoughts field for ToT validation (if present)
            thoughts = command_json.get('thoughts', {})
            if thoughts and isinstance(command_input, dict):
                command_input['thoughts'] = thoughts
        except Exception as e:
            fc_logger.error(
                f'\nRESPONSE:{response}\nCommond json parsing error: {e}')
            print('Not in given json format, retrying...')
            return None, self.prompt_handler.insist_json()

        # Then check if the command is valid
        if command_name not in self.command_handlers:
            fc_logger.error(f'Unknown command: {command_name}')
            available_commands = ', '.join(self.command_handlers.keys())
            prompt_addition = self.prompt_handler.insist_available_commands(
                action=available_commands)
            return None, prompt_addition

        return self.command_handlers[command_name](command_input,
                                                   obs_input_prompt,
                                                   current_avail_actions)
    
    # ========================================
    # ToT (Tree-of-Thought) Planning Methods
    # ========================================
    
    def choose_action(self, input_prompt, avail_action_list, interact_timeout=60):
        """
        Override choose_action to conditionally use ToT planning based on configuration
        """
        # Advisor (only has 'suggestion' or 'plan' action) does not use ToT
        # Check if this is advisor by role or by action list
        has_role_attr = hasattr(self, 'role')
        role_is_advisor = has_role_attr and self.role == 'advisor'
        action_list_is_advisor = len(avail_action_list) == 1 and avail_action_list[0] in ['suggestion', 'plan']
        is_advisor = role_is_advisor or action_list_is_advisor
        
        # CRITICAL: Advisor should NEVER use ToT planning
        # Advisor uses simple prompt (advisor_advise.txt) which expects simple JSON response, not ToT format
        if USE_TOT_PLANNING and not is_advisor:
            return self.choose_action_with_tot(input_prompt, avail_action_list, interact_timeout)
        else:
            # Use original single-step decision logic for Advisor or when ToT is disabled
            return super().choose_action(input_prompt, avail_action_list, interact_timeout)
    
    def _check_subtask_complete(self, input_prompt, avail_action_list=None):
        """
        Check if current sub-task is complete based on observation, available actions, and sub-task goal.
        Returns True if sub-task is complete, False otherwise.
        """
        if not self.current_subtask or not self.subtask_goal:
            return False
        
        # Check completion based on sub-task goal
        goal_lower = self.subtask_goal.lower() if self.subtask_goal else ""
        subtask_lower = self.current_subtask.lower()
        
        # CRITICAL: Check if Advisor's suggestion conflicts with current sub-task
        general_advise = getattr(self, 'general_advise', '')
        if general_advise:
            advise_lower = general_advise.lower()
            # If Advisor explicitly says "switch to" or "do NOT", and it conflicts with sub-task, cancel sub-task
            if any(phrase in advise_lower for phrase in ['switch to produce', 'do not produce', "don't produce"]):
                if 'produce settlers' in subtask_lower and ('barracks' in advise_lower or 'granary' in advise_lower):
                    # Advisor wants buildings, but sub-task is Settlers - CANCEL!
                    return True  # Mark as complete to cancel it
                elif 'produce warriors' in subtask_lower and ('barracks' in advise_lower or 'do not' in advise_lower):
                    # Advisor wants buildings, but sub-task is Warriors - CANCEL!
                    return True  # Mark as complete to cancel it
        
        # Check coordination context for location-based completion
        coordination_context = getattr(self, 'coordination_context', '')
        
        # Check available actions for completion signals
        avail_actions_lower = [a.lower() for a in (avail_action_list or [])]
        
        # Production-related sub-tasks: Check if production has changed or completed
        if "produce" in subtask_lower:
            # CRITICAL: If Advisor explicitly says "switch to produce X", and sub-task is "produce Y" (Y != X)
            # This means sub-task should be cancelled (completed by switching)
            if general_advise:
                advise_lower = general_advise.lower()
                if 'switch to produce' in advise_lower:
                    # Extract what Advisor wants to produce
                    if 'barracks' in advise_lower and 'settlers' in subtask_lower:
                        # Advisor wants Barracks, but sub-task is Settlers - sub-task should be cancelled
                        return True
                    if 'barracks' in advise_lower and 'warriors' in subtask_lower:
                        # Advisor wants Barracks, but sub-task is Warriors - sub-task should be cancelled
                        return True
                    if ('granary' in advise_lower or 'library' in advise_lower) and 'settlers' in subtask_lower:
                        # Advisor wants buildings, but sub-task is Settlers - sub-task should be cancelled
                        return True
            
            # If sub-task mentions "committed for X turns" or "for X turns", check if we've exceeded reasonable time
            if "turn" in goal_lower or "turn" in subtask_lower:
                # Extract number of turns if mentioned
                import re
                turn_match = re.search(r'(\d+)\s*turns?', goal_lower + ' ' + subtask_lower)
                if turn_match:
                    max_turns = int(turn_match.group(1))
                    # Check if we've been on this sub-task for too long
                    # This is a heuristic - if sub-task mentions "X turns" and we've been doing it, consider it done
                    # But this is tricky without tracking turn count - rely on Advisor's explicit instructions instead
                    pass
            
            # If sub-task is "continue producing X", and Advisor says "switch to produce Y"
            # This means sub-task should be cancelled
            if "continue producing" in subtask_lower:
                if general_advise and 'switch to' in general_advise.lower():
                    # Advisor wants to switch, so "continue producing" sub-task should be cancelled
                    return True
        
        # "Find Settlers" or "adjacent to Settlers" -> check if embark action is available
        if "find settlers" in subtask_lower or "adjacent to settlers" in goal_lower:
            # If embark action is available, we're adjacent to Settlers (sub-task complete)
            if any("embark" in a for a in avail_actions_lower):
                return True
            # Also check coordination context
            if "settlers" in coordination_context.lower() and "adjacent" in coordination_context.lower():
                return True
        
        # "Move to Trireme" or "adjacent to Trireme" -> check if embark action is available
        if "move to trireme" in subtask_lower or "adjacent to trireme" in goal_lower:
            # If embark action is available, we're adjacent to Trireme (sub-task complete)
            if any("embark" in a for a in avail_actions_lower):
                return True
            # Also check coordination context
            if "trireme" in coordination_context.lower() and "adjacent" in coordination_context.lower():
                return True
        
        # "Embark" sub-task -> check if we're transported
        if "embark" in subtask_lower:
            # Check if disembark is available (means we're transported)
            if any("disembark" in a for a in avail_actions_lower):
                return True
        
        # "Disembark" sub-task -> check if we've disembarked (no longer transported)
        if "disembark" in subtask_lower:
            # Check if we can move (means we've disembarked)
            if any("move" in a for a in avail_actions_lower):
                return True
        
        # "Move to destination" -> check if we're at destination (land tile, can disembark)
        if "move to destination" in subtask_lower or "at destination" in goal_lower:
            # If disembark is available, we're at destination
            if any("disembark" in a for a in avail_actions_lower):
                return True
        
        return False
    
    def choose_action_with_tot(self, input_prompt, avail_action_list, interact_timeout=60):
        """
        Use ToT multi-path planning to choose action.
        Sub-task level: If a sub-task is active, continue executing until sub-task is complete.
        Otherwise, plan a new sub-task.
        """
        # PRIORITY 0: Check if Advisor's suggestion conflicts with current sub-task
        general_advise = getattr(self, 'general_advise', '')
        if self.current_subtask and general_advise:
            advise_lower = general_advise.lower()
            subtask_lower = self.current_subtask.lower()
            
            # If Advisor explicitly says "switch to" or "do NOT", and it conflicts with sub-task, cancel sub-task
            if any(phrase in advise_lower for phrase in ['switch to produce', 'do not produce', "don't produce", 'produce']):
                if 'produce settlers' in subtask_lower and ('barracks' in advise_lower or 'granary' in advise_lower or 'library' in advise_lower):
                    # Advisor wants buildings, but sub-task is Settlers - CANCEL!
                    print(f'[Sub-task] {self.name} CANCELLED: Advisor says "{general_advise}" conflicts with sub-task "{self.current_subtask}"', flush=True)
                    self.subtask_path = None
                    self.subtask_step = 0
                    self.current_subtask = None
                    self.subtask_goal = None
                elif 'produce warriors' in subtask_lower and ('barracks' in advise_lower or 'do not' in advise_lower):
                    # Advisor wants buildings, but sub-task is Warriors - CANCEL!
                    print(f'[Sub-task] {self.name} CANCELLED: Advisor says "{general_advise}" conflicts with sub-task "{self.current_subtask}"', flush=True)
                    self.subtask_path = None
                    self.subtask_step = 0
                    self.current_subtask = None
                    self.subtask_goal = None
        
        # PRIORITY 1: Check if we have an active sub-task path and can continue executing it
        if self.subtask_path is not None:
            # Check if sub-task path is complete (all steps executed)
            if self.subtask_step >= len(self.subtask_path):
                # Sub-task path completed, check if sub-task is actually complete
                if self._check_subtask_complete(input_prompt, avail_action_list):
                    fc_logger.info(f'[Sub-task] {self.name} sub-task "{self.current_subtask}" completed!')
                    print(f'[Sub-task] {self.name} sub-task "{self.current_subtask}" completed!', flush=True)
                    self.subtask_path = None
                    self.subtask_step = 0
                    self.current_subtask = None
                    self.subtask_goal = None
                else:
                    # Path completed but sub-task not complete, need to replan
                    print(f'[Sub-task] {self.name} path completed but "{self.current_subtask}" not done, replanning', flush=True)
                    self.subtask_path = None
                    self.subtask_step = 0
                    # Keep current_subtask and subtask_goal for next planning
            else:
                # Check if sub-task is already complete (based on observation and available actions)
                if self._check_subtask_complete(input_prompt, avail_action_list):
                    print(f'[Sub-task] {self.name} "{self.current_subtask}" completed!', flush=True)
                    self.subtask_path = None
                    self.subtask_step = 0
                    self.current_subtask = None
                    self.subtask_goal = None
                else:
                    # Continue executing sub-task path
                    next_action = self.subtask_path[self.subtask_step]
                    lower_avail_actions = [x.lower() for x in avail_action_list]
                    if next_action.lower() in lower_avail_actions:
                        matching_action = next((x for x in avail_action_list if x.lower() == next_action.lower()), None)
                        if matching_action:
                            self.subtask_step += 1
                            print(f'[Sub-task] {self.name} "{self.current_subtask}" step {self.subtask_step}/{len(self.subtask_path)}: {matching_action}', flush=True)
                            return matching_action
                        else:
                            # Action not available, clear sub-task path and replan
                            fc_logger.warning(f'[Sub-task] {self.name} sub-task path action "{next_action}" not available, replanning sub-task')
                            self.subtask_path = None
                            self.subtask_step = 0
                    else:
                        # Action not available, clear sub-task path and replan
                        fc_logger.warning(f'[Sub-task] {self.name} sub-task path action "{next_action}" not in available actions, replanning sub-task')
                        self.subtask_path = None
                        self.subtask_step = 0
        
        # PRIORITY 2: Fallback to old path execution (for backward compatibility)
        if self.current_path and self.current_path_step < len(self.current_path):
            next_action = self.current_path[self.current_path_step]
            lower_avail_actions = [x.lower() for x in avail_action_list]
            if next_action.lower() in lower_avail_actions:
                matching_action = next((x for x in avail_action_list if x.lower() == next_action.lower()), None)
                if matching_action:
                    self.current_path_step += 1
                    fc_logger.info(f'[ToT] {self.name} executing path step {self.current_path_step}/{len(self.current_path)}: {matching_action}')
                    return matching_action
                else:
                    self.current_path = None
                    self.current_path_step = 0
            else:
                self.current_path = None
                self.current_path_step = 0
        
        # No active path or path completed - plan a new path
        exec_action_name = None
        prompt_addition = ''
        start_time = time.time()
        
        # Build ToT prompt
        tot_prompt = self.build_tot_prompt(input_prompt, avail_action_list)
        
        while exec_action_name is None:
            if time.time() - start_time < interact_timeout:
                try:
                    response = self.generate_command(tot_prompt + prompt_addition)
                    exec_action_name, prompt_addition = self.process_command(
                        response, input_prompt, avail_action_list)
                    self.dialogue += [response['choices'][0]['message']]
                    
                    if exec_action_name:
                        print(f'[ToT] {self.name} selected action: {exec_action_name}', flush=True)
                        # Record action for trajectory collection
                        if hasattr(self, 'current_actions'):
                            if not isinstance(self.current_actions, list):
                                self.current_actions = []
                            self.current_actions.append(exec_action_name)
                        
                        # Store the planned path for future execution
                        # This will be done in handle_command_final_decision after parsing paths
                
                except Exception as e:
                    fc_logger.error(f'[ToT] Error when choosing action: {str(e)}')
                    print(f'[ToT] Error when choosing action: {str(e)}', flush=True)
                    fc_logger.error('[ToT] Retrying...')
                    continue
            else:
                exec_action_name = random.choice(avail_action_list)
                fc_logger.debug(f'[ToT] Timeout, randomly choose: {exec_action_name}')
                print(f'[ToT] Timeout, randomly choose: {exec_action_name}', flush=True)
                break
        
        return exec_action_name
    
    def build_tot_prompt(self, obs_input_prompt, avail_action_list):
        """
        Build ToT planning prompt with all context including task state.
        
        Args:
            obs_input_prompt: Original observation input
            avail_action_list: Available actions list
            
        Returns:
            Complete ToT prompt with all context
        """
        # Extract observation info from obs_input_prompt
        observation_info = ""
        if obs_input_prompt:
            # Extract zoomed-out and zoomed-in observations
            lines = obs_input_prompt.split('\n')
            obs_lines = []
            for line in lines:
                if 'zoomed-out observation' in line or 'zoomed-in observation' in line or \
                   'producing' in line.lower() or 'production_progress' in line.lower():
                    obs_lines.append(line)
            if obs_lines:
                observation_info = '\n'.join(obs_lines)
        
        # Format available actions as indexed list
        indexed_actions = []
        for idx, action in enumerate(avail_action_list, start=1):
            indexed_actions.append(f"[{idx}] {action}")
        actions_str = '\n'.join(indexed_actions)
        
        # Get Advisor's suggestion and task description (if available)
        general_advise = getattr(self, 'general_advise', 'Explore and develop your civilization.')
        task_description = getattr(self, 'task_description', 'general gameplay')
        # Ensure task description is not empty or default
        if not task_description or task_description == 'general gameplay':
            task_description = ''
        
        # Get task type for display and skills loading
        task_type = getattr(self, 'task_type', '')
        # If task_type is empty or looks like a description, try to get from minitask_info
        if not task_type or len(task_type) > 50 or ' ' in task_type[:20]:
            # Might be a description, not an identifier - try to get actual type
            # This will be handled by mastaba_agent passing the correct type
            pass
        
        # Get real unit type from observations (priority), then blackboard, then fallback
        unit_name = getattr(self, 'unit_name', '')
        real_unit_type = None
        
        # Priority 1: Get from observations (passed from mastaba_agent)
        unit_type_from_obs = getattr(self, 'unit_type_from_obs', None)
        if unit_type_from_obs and unit_type_from_obs != 'Unknown' and unit_type_from_obs != 'unit':
            real_unit_type = unit_type_from_obs
        
        # Priority 2: Get from blackboard
        if not real_unit_type:
            blackboard = getattr(self, 'blackboard', None)
            if blackboard and hasattr(blackboard, 'unit_states'):
                unit_state = blackboard.unit_states.get(unit_name)
                if unit_state and 'unit_type' in unit_state:
                    unit_type_from_bb = unit_state['unit_type']
                    if unit_type_from_bb and unit_type_from_bb != 'Unknown' and unit_type_from_bb != 'unit':
                        real_unit_type = unit_type_from_bb
        
        # Fallback: try to extract from unit_name if it's not "unit"
        if not real_unit_type:
            unit_type_from_name = unit_name.split()[0] if ' ' in unit_name else unit_name
            if unit_type_from_name.lower() != 'unit':
                real_unit_type = unit_type_from_name
            else:
                # Last resort: try to infer from available actions
                # "embark" suggests Settlers, "transport" actions suggest transport units
                action_str_lower = ' '.join(avail_action_list).lower()
                if 'embark' in action_str_lower:
                    real_unit_type = 'Settlers'  # Settlers can embark
                elif any(t in action_str_lower for t in ['cultivate', 'irrigate', 'mine', 'build road']):
                    real_unit_type = 'Workers'  # Workers can improve tiles
                else:
                    real_unit_type = 'unit'  # Unknown, will skip skill loading
        
        # Extract unit_id from unit_name for role_name construction
        unit_id = None
        if ' ' in unit_name:
            parts = unit_name.split()
            if len(parts) >= 2 and parts[-1].isdigit():
                unit_id = parts[-1]
        
        # Build role_name using real_unit_type if available
        if real_unit_type and real_unit_type != 'Unknown' and real_unit_type != 'unit' and unit_id:
            role_name = f"{real_unit_type} {unit_id}"
        elif real_unit_type and real_unit_type != 'Unknown' and real_unit_type != 'unit':
            role_name = f"{real_unit_type} ({unit_name})"
        else:
            role_name = unit_name  # Fallback to original
        
        # Get reflection map (if available)
        reflection_map = getattr(self, 'reflection_map', [])
        reflection_text = ""
        if reflection_map and len(reflection_map) > 0:
            reflection_text = "\n**Important: Learning from Failures**\n"
            for ref in reflection_map:
                if isinstance(ref, dict) and 'reflection' in ref:
                    reflection_text += f"- {ref['reflection']}\n"
                elif isinstance(ref, str):
                    reflection_text += f"- {ref}\n"
        
        # Get coordination context
        coordination_context = getattr(self, 'coordination_context', '')
        
        # Get tactical task assignment
        tactical_hint = getattr(self, 'tactical_hint', '')
        
        # Load game rules (cached to avoid reading file every time)
        global _GAME_RULES_CACHE
        if _GAME_RULES_CACHE is None:
            game_rules_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                'prompt_collections', 'civ_prompts', 'freeciv_game_rules.txt'
            )
            _GAME_RULES_CACHE = ""
            if os.path.exists(game_rules_path):
                try:
                    with open(game_rules_path, 'r', encoding='utf-8') as f:
                        _GAME_RULES_CACHE = f.read()
                    fc_logger.info(f'[ToT] Loaded game rules ({len(_GAME_RULES_CACHE)} chars), cached')
                except Exception as e:
                    fc_logger.warning(f'[ToT] Failed to load game rules: {e}')
        game_rules = _GAME_RULES_CACHE
        
        # Load worker skill from blackboard (skills are loaded once at task start)
        worker_skill_text = ""
        role_specific_task_desc = ""
        blackboard = getattr(self, 'blackboard', None)
        
        # Get skill from blackboard if available
        if blackboard and hasattr(blackboard, 'worker_skills') and real_unit_type:
            # Try exact match first
            if real_unit_type in blackboard.worker_skills:
                worker_skill_text = blackboard.worker_skills[real_unit_type]
                fc_logger.debug(f"[Skills] Loaded from blackboard: {real_unit_type} ({len(worker_skill_text)} chars)")
            else:
                # Try case-insensitive match or singular/plural variants
                unit_type_lower = real_unit_type.lower()
                for stored_type, skill_content in blackboard.worker_skills.items():
                    if stored_type == '_common':
                        continue  # Skip common skills for now
                    stored_lower = stored_type.lower()
                    # Check if matches (handle singular/plural and case)
                    if (stored_lower == unit_type_lower or
                        (stored_lower.endswith('s') and stored_lower[:-1] == unit_type_lower) or
                        (unit_type_lower.endswith('s') and unit_type_lower[:-1] == stored_lower) or
                        (unit_type_lower == 'settler' and stored_lower == 'settlers') or
                        (unit_type_lower == 'settlers' and stored_lower == 'settler') or
                        (unit_type_lower == 'worker' and stored_lower == 'workers') or
                        (unit_type_lower == 'workers' and stored_lower == 'worker')):
                        worker_skill_text = skill_content
                        print(f'[Skills] Loaded from blackboard (matched {stored_type}): {real_unit_type} ({len(worker_skill_text)} chars)', flush=True)
                        fc_logger.debug(f"[Skills] Loaded from blackboard (matched {stored_type}): {real_unit_type} ({len(worker_skill_text)} chars)")
                        break
            
            # Note: Common skills are already included in blackboard.worker_skills[unit_type] 
            # (added by load_worker_skill in _load_worker_skills_to_blackboard)
            # So we don't need to add them again here
            
            # Extract role-specific task description
            if worker_skill_text:
                lines = worker_skill_text.split('\n')
                for i, line in enumerate(lines):
                    if 'When advice' in line:
                        role_specific_task_desc = line.strip()
                        break
        
        # Simplify task description based on role
        if role_specific_task_desc:
            # Use role-specific description from skills
            task_description = role_specific_task_desc
        elif real_unit_type and task_type:
            # Generate simplified description based on role and task
            if task_type == 'development_transport':
                if real_unit_type.lower() in ['settler', 'settlers']:
                    task_description = "Wait for Trireme to load you, then be transported to destination"
                elif 'trireme' in real_unit_type.lower():
                    task_description = "Move to Settlers location, load them, then transport to destination"
                else:
                    task_description = task_description  # Keep original
            else:
                task_description = task_description  # Keep original for other tasks
        
        # Filter Advisor suggestion based on role (only show relevant parts)
        if real_unit_type and general_advise:
            # Extract role-relevant parts from advisor suggestion
            advise_lines = general_advise.split('.')
            relevant_advise = []
            unit_type_lower = real_unit_type.lower()
            unit_id = None
            if ' ' in unit_name:
                parts = unit_name.split()
                if len(parts) >= 2 and parts[-1].isdigit():
                    unit_id = parts[-1]
            
            for line in advise_lines:
                line_lower = line.lower()
                line_stripped = line.strip()
                
                # For Settlers: look for "Settler" or "Settlers" with ID match
                if unit_type_lower in ['settler', 'settlers']:
                    # Check if this line mentions Settler and matches this unit's ID
                    if 'settler' in line_lower:
                        # If unit_id is specified, check if line mentions this ID
                        if unit_id and unit_id in line_stripped:
                            relevant_advise.append(line_stripped)
                        elif not unit_id or f'settler' in line_lower and (unit_id is None or unit_id not in line_stripped):
                            # General Settler advice (no specific ID) or matches this unit
                            if 'build city' in line_lower or 'wait' in line_lower or 'embark' in line_lower or 'disembark' in line_lower:
                                relevant_advise.append(line_stripped)
                
                # For Workers: look for "Worker" or "Workers" with ID match
                elif unit_type_lower in ['worker', 'workers']:
                    if 'worker' in line_lower:
                        if unit_id and unit_id in line_stripped:
                            relevant_advise.append(line_stripped)
                        elif not unit_id or (unit_id is None or unit_id not in line_stripped):
                            # General Worker advice
                            if 'work' in line_lower or 'build road' in line_lower or 'cultivate' in line_lower or 'irrigation' in line_lower:
                                relevant_advise.append(line_stripped)
                
                # For Explorers: look for "Explorer" with ID match
                elif unit_type_lower in ['explorer', 'explorers']:
                    if 'explorer' in line_lower:
                        if unit_id and unit_id in line_stripped:
                            relevant_advise.append(line_stripped)
                        elif not unit_id or (unit_id is None or unit_id not in line_stripped):
                            # General Explorer advice
                            if 'explore' in line_lower or 'move' in line_lower or 'scout' in line_lower:
                                relevant_advise.append(line_stripped)
                    # CRITICAL: Do NOT include Settler advice for Explorers
                    elif 'settler' in line_lower and 'build city' in line_lower:
                        # Skip - this is for Settlers, not Explorers
                        continue
                
                # For Trireme: look for "Trireme", "move", "transport"
                elif 'trireme' in unit_type_lower:
                    if 'trireme' in line_lower or ('move' in line_lower and 'settler' in line_lower):
                        relevant_advise.append(line_stripped)
                
                # For cities: look for city-related advice
                elif unit_type_lower == 'city':
                    if 'city' in line_lower or 'produce' in line_lower or 'production' in line_lower:
                        relevant_advise.append(line_stripped)
            
            if relevant_advise:
                general_advise = '. '.join(relevant_advise) + '.'
            else:
                # If no relevant advice found, provide a default based on role
                # CRITICAL: Make defaults more explicit and actionable
                if unit_type_lower in ['explorer', 'explorers']:
                    general_advise = f"Explorer {unit_id if unit_id else ''}, move North to explore systematically. Report findings."
                elif unit_type_lower in ['worker', 'workers']:
                    # CRITICAL: Provide specific action, not vague "work actions"
                    # Try to diversify: use unit_id to assign different actions
                    if unit_id:
                        # Assign different actions based on ID (simple diversification)
                        action_map = {'0': 'build road', '1': 'cultivate', '2': 'irrigation', '3': 'mine', '4': 'plant'}
                        last_digit = unit_id[-1] if unit_id else '0'
                        action = action_map.get(last_digit, 'build road')
                        general_advise = f"Workers {unit_id}, use '{action}' action. Do NOT just move."
                    else:
                        general_advise = f"Workers, use 'build road' action. Do NOT just move."
                elif unit_type_lower in ['settler', 'settlers']:
                    general_advise = f"Settlers {unit_id if unit_id else ''}, use 'build city' action IMMEDIATELY if available. Do NOT move or explore."
                elif unit_type_lower == 'city':
                    # CRITICAL: Cities need explicit production instructions
                    general_advise = f"City {unit_id if unit_id else ''}, produce 'Barracks' (or 'Granary' or 'Library'). Do NOT produce units (Settlers/Warriors). Do NOT switch production."
                # Otherwise keep original (might be general)
        
        # Check for long-term plan (for cities only)
        plan_context = ""
        unit_name = getattr(self, 'unit_name', '')
        if unit_name.startswith('city '):
            city_name = unit_name
            blackboard = getattr(self, 'blackboard', None)
            if blackboard and hasattr(blackboard, 'get_city_plan'):
                city_plan = blackboard.get_city_plan(city_name)
                if city_plan and city_plan.get('status') == 'active':
                    # Has plan: show plan, require continuation
                    plan_validity_warning = ""
                    if not city_plan.get('is_valid', True):
                        plan_validity_warning = f"\n\n **WARNING: This plan may not match the task goal!**\n- Current plan: Produce {city_plan['goal_item']}\n- **You should reconsider if this matches the task goal!**\n"
                    
                    plan_context = f"""
## Your Long-term Plan

**Current Plan:**
- Goal: Produce {city_plan['goal_item']}
- Estimated Turns: {city_plan['estimated_turns']}
- Started: Turn {city_plan['start_turn']}
- Status: Active
- Reason: {city_plan.get('reason', 'N/A')}
{plan_validity_warning}
**Your Commitment:**
- You committed to produce {city_plan['goal_item']} for {city_plan['estimated_turns']} turns
- **CRITICAL: Continue production (do NOT switch unless absolutely necessary!)**
- Switching production will lose all accumulated shields!
"""
                else:
                    # No plan: require plan generation
                    plan_context = """
## Long-term Planning Required

**You need to generate a long-term plan:**

Think backwards from your goal:
1. **GOAL**: What is the task goal?
2. **REQUIREMENT**: What action/state is needed to achieve it?
3. **ESTIMATE**: How many turns will it take?
4. **COMMITMENT**: Make a plan and commit to it

**After generating the plan, you MUST continue executing it in future turns.**
"""
        
        # Get unit name and type
        unit_name = getattr(self, 'unit_name', '')
        unit_type = unit_name.split()[0] if ' ' in unit_name else unit_name
        
        # Check if we have an active sub-task
        current_subtask = getattr(self, 'current_subtask', None)
        subtask_goal = getattr(self, 'subtask_goal', None)
        
        # Build current sub-task context
        current_subtask_context = ""
        if current_subtask:
            if self.subtask_path and self.subtask_step < len(self.subtask_path):
                # Active sub-task with path - continue executing
                next_action = self.subtask_path[self.subtask_step]
                remaining_steps = len(self.subtask_path) - self.subtask_step
                current_subtask_context = f"""**Current Sub-task:**
- Sub-task: {current_subtask}
- Completion condition: {subtask_goal}
- Next action: {next_action}
- Remaining steps: {remaining_steps}
"""
            else:
                # Sub-task exists but no path - need to plan
                current_subtask_context = f"""**Current Sub-task:**
- Sub-task: {current_subtask}
- Completion condition: {subtask_goal}
- **You need to plan a path to complete this sub-task.**
"""
        else:
            # No sub-task - prompt to identify
            current_subtask_context = "**Next Step:** Identify your current sub-task based on your role and the task goal above."
        
        # Build planning instructions (use cached template, only update dynamic parts)
        if current_subtask and self.subtask_path and self.subtask_step < len(self.subtask_path):
            # Continue executing - dynamic content, not cached
            next_action = self.subtask_path[self.subtask_step]
            planning_instructions = f"""Continue executing your current sub-task path. Next action: {next_action}"""
        else:
            # Plan new sub-task or path - cache this template
            if not self._cached_planning_instructions:
                self._cached_planning_instructions = """Think step by step:

**Step 1: Extract your Current Target from Advisor's Suggestion**
- **CRITICAL FIRST STEP**: Read the "Advisor's Suggestion" section above
- **What specific action does Advisor want you to do?** (e.g., "use 'build city' action", "use work action", "move to (X, Y)")
- **What should you NOT do?** (e.g., "do NOT move", "do NOT explore")
- **Your Current Target**: [Write down the explicit target - this is your primary objective for this turn]

**Step 2: Think about your goal**
- **CRITICAL FIRST**: Check if you have a current sub-task. If Advisor's Suggestion explicitly contradicts your current sub-task (e.g., Advisor says "switch to produce Barracks" but your sub-task is "continue producing Settlers"), you MUST cancel the current sub-task and create a new one that aligns with Advisor's instruction.
- What is your current sub-task? What needs to be accomplished?
- **For production sub-tasks**: Provide a CLEAR, OBSERVABLE completion condition. Examples:
  - ✅ GOOD: "City is producing Barracks" (can be checked by observing production status)
  - ✅ GOOD: "Production switched to Barracks" (can be checked by observing production change)
  - ❌ BAD: "after accumulating sufficient shields over the next turns" (too vague, no clear end)
  - ❌ BAD: "committed for 10 turns" (no way to verify when 10 turns have passed)
- What are the completion conditions? When will this sub-task be considered done?
- **How does your Current Target relate to your sub-task?** If they conflict, prioritize Current Target (Advisor's instruction)!

**Step 3: Think about the current situation**
- What is your current state? (location, capabilities, etc.)
- What is the state of other relevant units? (e.g., if you're a Trireme, where is the Settler? If you're waiting for another unit, what is their status?)
- Are there any coordination hints or requests from other units?

**Step 4: Think about your options with Behavior Scoring**
- Review the available actions below
- For each relevant action, you MUST:
  1. **Calculate the resulting position**: If it's a movement action, calculate where you will be after executing it (use coordinate rules: East→X+1, West→X-1, North→Y-1, South→Y+1, etc.)
  2. **Verify the result**: Check if this resulting position actually helps you progress toward your goal
  3. **BEHAVIOR SCORE**: Does this action match your Current Target?
     - **HIGH score (✅)**: Action matches Advisor's explicit instruction (e.g., Advisor says "use 'build city'", you choose "build city")
     - **LOW score (❌)**: Action contradicts Advisor's instruction (e.g., Advisor says "use 'build city' NOW", you choose "move")
     - **FORBIDDEN (❌)**: Action violates "do NOT" constraints (e.g., moving when told "do NOT move")
- **CRITICAL**: Actions that contradict your Current Target should be penalized (LOW score) and avoided

**Step 5: Choose your action**
- Based on your Current Target, goal, current situation, and behavior scores, select the action with HIGHEST behavior score
- **CRITICAL**: If Advisor says "use X action NOW", you MUST choose X action (not movement or exploration)
- Double-check: Does the chosen action match your Current Target? If not, reconsider."""
            planning_instructions = self._cached_planning_instructions
        
        # Try to load ToT prompt template
        try:
            tot_template = self.prompt_handler.generate(
                'tot_planning_prompt',
                task_type=task_type,
                task_description=task_description,
                plan_context=plan_context,
                role_name=role_name,
                worker_skill=worker_skill_text,
                general_advise=general_advise,
                observation_info=observation_info,
                tactical_hint=tactical_hint,
                coordination_context=coordination_context,
                current_subtask_context=current_subtask_context,
                reflection_text=reflection_text,
                planning_instructions=planning_instructions,
                available_actions_list=actions_str,
                num_actions=len(avail_action_list)
            )
        except Exception as e:
            # If template doesn't exist, log error and return basic prompt
            fc_logger.error(f'[ToT] Failed to load tot_planning_prompt template: {e}')
            # Return a minimal prompt as fallback
            tot_template = f"""You are playing FreeCiv. Choose the best action for this turn.

**Task:** {task_type}
{task_description}

**Your Role:** {unit_name}
**Advisor's Suggestion:** {general_advise}

**Current Situation:**
{tactical_hint}
{coordination_context}

**Available Actions:**
{actions_str}

**Planning Instructions:**
{planning_instructions}

**Response Format:** Output valid JSON with "thoughts" and "command" fields.
"""
        
        # Return complete prompt (no longer concatenating with obs_input_prompt)
        return tot_template
    
    def _get_task_specific_guidance(self, task_description):
        """
        Get task-specific objective and domain knowledge (NO fixed scoring rules).
        
        The scoring is now DYNAMIC - generated by the LLM based on its causal analysis
        in the ToT prompt. We only provide domain knowledge here.
        
        Args:
            task_description: Description of the current task
            
        Returns:
            Tuple of (task_objective_section, scoring_guidance)
        """
        # Domain knowledge about the task (helps LLM understand context)
        # NOTE: We no longer provide fixed scoring rules! 
        # The LLM will generate dynamic scoring based on its bottleneck analysis.
        
        # SIMPLIFIED: Just state the goal, let LLM reason naturally
        # No task-specific rules - LLM should figure it out:
        # Goal → What's needed → What's missing → What action fixes it
        
        task_objective_section = f"**Task Goal:** {task_description if task_description else 'General gameplay'}"
        
        # Simple scoring guidance - LLM creates its own rules
        scoring_guidance = """
**SCORING: Think about what gets you closer to the goal**

- Actions that directly achieve the goal: highest score
- Actions that prepare for the goal: medium score  
- Actions that don't help: low score
- Actions that make things worse: negative score

**Penalty for illegal actions:** -5 if action not in available list
"""
        
        return task_objective_section, scoring_guidance
    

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
import time
import threading
from typing import List, Dict
from dataclasses import dataclass
import numpy as np
from agents.workers.mastaba_worker import MastabaWorker
from agents.baselang_agent import BaseLangAgent
from agents.skills_loader import SkillsLoader
from civrealm.freeciv.utils.unit_improvement_const import UNIT_TYPES, IMPR_TYPES
from config import INDIVIDUAL_PROMPT_DEFAULT as INDIVIDUAL_PROMPT_DEFAULT, \
    PROMPT_SOLUTIONS


# ============================================================================
# State Extractors - Extract complete game state for LLM understanding
# ============================================================================

class CityStateExtractor:
    """Extract complete city state information for LLM"""
    
    @staticmethod
    def extract_city_state(city_obs: Dict) -> Dict:
        """Extract comprehensive city state"""
        # Extract production information
        production_kind = city_obs.get('production_kind', -1)
        shield_stock = city_obs.get('shield_stock', 0)
        
        # Extract resources - use the actual output values
        food_prod = city_obs.get('food_prod', 0)
        prod_output = city_obs.get('prod_output', 0)  # This is shields per turn
        trade_prod = city_obs.get('trade_prod', 0)
        
        # Get surplus (net after consumption)
        surplus = city_obs.get('surplus', [0, 0, 0])
        food_surplus = surplus[0] if len(surplus) > 0 else 0
        shield_surplus = surplus[1] if len(surplus) > 1 else 0
        trade_surplus = surplus[2] if len(surplus) > 2 else 0
        
        # Get production info
        producing = city_obs.get('producing', 'NOTHING')
        production_cost = city_obs.get('production_cost', 0)
        turns_to_complete = 999
        if prod_output > 0 and production_cost > shield_stock:
            turns_to_complete = (production_cost - shield_stock) // prod_output + 1
        
        return {
            'name': city_obs.get('name', 'Unknown'),
            'id': city_obs.get('id', -1),
            'size': city_obs.get('size', 0),
            'location': (city_obs.get('x', 0), city_obs.get('y', 0)),
            'production': {
                'item': producing,
                'progress': shield_stock,
                'cost': production_cost,
                'per_turn': prod_output,  # Actual shields per turn
                'turns_left': turns_to_complete
            },
            'resources': {
                # Actual production rates (CRITICAL!)
                'food_per_turn': food_prod,
                'shields_per_turn': prod_output,
                'trade_per_turn': trade_prod,
                # Surplus (net after consumption)
                'food_surplus': food_surplus,
                'shield_surplus': shield_surplus,
                'trade_surplus': trade_surplus,
                # Stocks
                'food_stock': city_obs.get('food_stock', 0),
                'shield_stock': shield_stock
            },
            'improvements': city_obs.get('improvements', []),
            'units_supported': city_obs.get('units_supported', 0),
            'citizens': {
                'total': city_obs.get('size', 0),
                'working': city_obs.get('workers', []),  # Which tiles are being worked
                'specialists': city_obs.get('specialists', [])
            }
        }
    
    @staticmethod
    def format_city_state_for_prompt(city_state: Dict) -> str:
        """Format city state for LLM prompt"""
        prod = city_state['production']
        res = city_state['resources']
        
        text = f"\n**City: {city_state['name']} (Size {city_state['size']})**\n"
        text += f"Location: {city_state['location']}\n"
        
        # Production status (CRITICAL for understanding!)
        text += f"\n**PRODUCTION STATUS:**\n"
        text += f"  - Currently producing: {prod['item']}\n"
        text += f"  - Progress: {prod['progress']}/{prod['cost']} shields\n"
        text += f"  - Production rate: {prod['per_turn']} shields/turn\n"
        
        if prod['turns_left'] < 999:
            text += f"  - Estimated completion: {prod['turns_left']} turns\n"
        
        # Resource production (CRITICAL for understanding!)
        text += f"\n**RESOURCE PRODUCTION:**\n"
        text += f"  - Food: {res['food_per_turn']}/turn (Stock: {res['food_stock']})\n"
        text += f"  - Shields: {res['shields_per_turn']}/turn (Stock: {res['shield_stock']})\n"
        text += f"  - Trade: {res['trade_per_turn']}/turn\n"
        
        # Citizens info
        text += f"\n**CITIZENS:**\n"
        text += f"  - Total population: {city_state['citizens']['total']}\n"
        text += f"  - Working tiles: {len(city_state['citizens']['working'])}\n"
        
        # Fix: Handle numpy array or list for improvements
        improvements = city_state.get('improvements', [])
        if improvements is not None and len(improvements) > 0:
            # Convert to list if it's a numpy array
            if hasattr(improvements, 'tolist'):
                improvements = improvements.tolist()
            text += f"\n**Improvements:** {', '.join(str(imp) for imp in improvements)}\n"
        
        return text


class UnitStateExtractor:
    """Extract complete unit state information for LLM"""
    
    @staticmethod
    def extract_unit_state(unit_obs: Dict) -> Dict:
        """Extract comprehensive unit state"""
        activity = unit_obs.get('activity', 'idle')
        activity_count = unit_obs.get('activity_count', 0)
        activity_target = unit_obs.get('activity_target', 0)
        
        turns_to_complete = 0
        if activity != 'idle' and activity_target > 0:
            turns_to_complete = max(1, activity_target - activity_count)
        
        unit_type = unit_obs.get('type', 'Unknown')
        
        # Check transported status (CRITICAL for transport tasks!)
        transported = unit_obs.get('transported', 0)
        transported_by = unit_obs.get('transported_by', 0)
        is_transported = transported > 0 if isinstance(transported, (int, float)) else bool(transported)
        
        return {
            'name': unit_obs.get('name', 'Unknown'),
            'id': unit_obs.get('id', -1),
            'type': unit_type,
            'location': (unit_obs.get('x', 0), unit_obs.get('y', 0)),
            'moves_left': unit_obs.get('moves_left', 0),
            'max_moves': unit_obs.get('max_moves', 3),
            'hp': unit_obs.get('hp', 10),
            'veteran_level': unit_obs.get('veteran', 0),
            'transported': is_transported,
            'transported_by': transported_by if is_transported else None,
            'activity': {
                'current': activity,
                'progress': activity_count,
                'target': activity_target,
                'turns_left': turns_to_complete
            },
            # Unit capabilities (for strategic planning)
            'capabilities': {
                'can_build_city': 'Settlers' in unit_type,
                'can_improve_tiles': 'Workers' in unit_type,
                'is_military': any(t in unit_type for t in ['Warriors', 'Phalanx', 'Legion', 'Musketeers', 'Cavalry']),
                'is_transport': 'Trireme' in unit_type or 'Galleon' in unit_type or 'Caravel' in unit_type,
                'is_explorer': 'Explorer' in unit_type or 'Diplomat' in unit_type
            }
        }
    
    @staticmethod
    def format_unit_state_for_prompt(unit_state: Dict, include_capabilities: bool = True) -> str:
        """Format unit state for LLM prompt"""
        text = f"\n**Unit: {unit_state['type']} '{unit_state['name']}' (ID {unit_state['id']})**\n"
        text += f"Location: {unit_state['location']}\n"
        text += f"Movement: {unit_state['moves_left']}/{unit_state['max_moves']} left\n"
        
        # CRITICAL: Show transported status (important for transport tasks!)
        if unit_state.get('transported', False):
            transported_by_id = unit_state.get('transported_by')
            if transported_by_id:
                text += f"**Status: TRANSPORTED** (on unit {transported_by_id})\n"
            else:
                text += f"**Status: TRANSPORTED** (on ship)\n"
        else:
            text += f"**Status: On land** (not transported)\n"
        
        if unit_state['activity']['current'] != 'idle':
            text += f"Activity: {unit_state['activity']['current']} "
            text += f"({unit_state['activity']['progress']}/{unit_state['activity']['target']}, "
            text += f"{unit_state['activity']['turns_left']} turns left)\n"
        
        if include_capabilities:
            caps = unit_state['capabilities']
            text += f"\n**Capabilities:**\n"
            if caps['can_build_city']:
                text += f"  - 🏙️ Can build cities (key for expansion!)\n"
            if caps['can_improve_tiles']:
                text += f"  - 🔨 Can improve tiles (roads, mines, irrigation)\n"
            if caps['is_military']:
                text += f"  - ⚔️ Military unit (combat, defense)\n"
            if caps['is_transport']:
                text += f"  - 🚢 Can transport units across water\n"
            if caps['is_explorer']:
                text += f"  - 🔍 Exploration/diplomacy unit\n"
        
        return text


class TaskStateExtractor:
    """Extract complete task state information for LLM"""
    
    @staticmethod
    def extract_task_state(minitask_info: Dict, turn: int) -> Dict:
        """Extract comprehensive task state"""
        task_type = minitask_info.get('type', 'unknown')
        current_score = minitask_info.get('mini_score', 0.0)
        goal_score = minitask_info.get('mini_goal', 0.0)
        max_turn = minitask_info.get('max_turn', 30)
        
        return {
            'type': task_type,
            'description': TaskStateExtractor._get_task_description(task_type),
            'goal_score': goal_score,
            'current_score': current_score,
            'gap': goal_score - current_score,
            'progress_percent': (current_score / goal_score * 100) if goal_score > 0 else 0,
            'turn': turn,
            'max_turn': max_turn,
            'turns_left': max_turn - turn,
            'success_criteria': TaskStateExtractor._get_success_criteria(task_type),
            'key_actions': TaskStateExtractor._get_key_actions(task_type)
        }
    
    @staticmethod
    def _get_task_description(task_type: str) -> str:
        """Get human-readable task description"""
        descriptions = {
            'development_build_infra': 'Build infrastructure improvements (Barracks, Granary, etc.) in cities',
            'development_build_city': 'Build a new city in a good location with nearby resources',
            'development_citytile_wonder': 'Build a Wonder (Pyramids, Eiffel Tower, etc.) in your city',
            'development_transport': 'Transport a Settler unit to destination using a Trireme',
        }
        return descriptions.get(task_type, 'Complete the assigned task')
    
    @staticmethod
    def _get_success_criteria(task_type: str) -> str:
        """Get success criteria for task"""
        criteria = {
            'development_build_infra': 'Complete at least one building (Barracks, Granary, etc.)',
            'development_build_city': 'Establish a new city in a resource-rich location',
            'development_citytile_wonder': 'Complete the Wonder construction',
            'development_transport': 'Deliver Settler to destination',
        }
        return criteria.get(task_type, 'Achieve goal score')
    
    @staticmethod
    def _get_key_actions(task_type: str) -> List[str]:
        """Get general hints for task - LLM should derive specific actions from game rules"""
        # Minimal hints - let LLM reason from game knowledge
        return ['Analyze the game state and apply game rules to achieve the objective']
    
    @staticmethod
    def format_task_state_for_prompt(task_state: Dict) -> str:
        """Format task state for LLM prompt"""
        text = f"\n**TASK: {task_state['description']}**\n"
        text += f"Progress: {task_state['current_score']:.2f}/{task_state['goal_score']:.2f} "
        text += f"({task_state['progress_percent']:.1f}% complete)\n"
        text += f"Turns: {task_state['turn']}/{task_state['max_turn']} ({task_state['turns_left']} left)\n"
        text += f"\n**Success Criteria:** {task_state['success_criteria']}\n"
        text += f"**Key Actions:**\n"
        for action in task_state['key_actions']:
            text += f"  - {action}\n"
        return text


class MapTileAnalyzer:
    """Analyze map tiles to provide strategic information for LLM"""
    
    @staticmethod
    def analyze_tiles_around_location(location: tuple, minimap_data: Dict, radius: int = 2) -> Dict:
        """
        Analyze tiles around a location to identify strategic opportunities.
        
        Args:
            location: (x, y) coordinates of the center
            minimap_data: The minimap dictionary from actor_dict['observations']['minimap']
            radius: Search radius in tiles
        
        Returns:
            Dict with tile analysis including:
            - mineable_tiles: tiles suitable for mining (hills, mountains)
            - irrigatable_tiles: tiles suitable for irrigation (grassland, plains)
            - resource_tiles: tiles with special resources
            - improved_tiles: tiles already improved
        """
        x, y = location
        
        analysis = {
            'mineable_tiles': [],
            'irrigatable_tiles': [],
            'resource_tiles': [],
            'improved_tiles': [],
            'road_tiles': [],
            'unimproved_tiles': []
        }
        
        # If minimap is empty or not provided, return empty analysis
        if not minimap_data:
            return analysis
        
        # Analyze tiles in radius
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                tile_x, tile_y = x + dx, y + dy
                tile_key = f"{tile_x},{tile_y}"
                
                if tile_key not in minimap_data:
                    continue
                
                tile_info = minimap_data[tile_key]
                terrain = tile_info.get('terrain', '')
                extras = tile_info.get('extras', [])
                
                # Categorize by terrain type
                if 'Hills' in terrain or 'Mountains' in terrain or 'Mountain' in terrain:
                    if 'Mine' not in extras:
                        analysis['mineable_tiles'].append({
                            'location': (tile_x, tile_y),
                            'terrain': terrain,
                            'distance': abs(dx) + abs(dy)
                        })
                
                if 'Grassland' in terrain or 'Plains' in terrain or 'Plain' in terrain:
                    if 'Irrigation' not in extras and 'Farmland' not in extras:
                        analysis['irrigatable_tiles'].append({
                            'location': (tile_x, tile_y),
                            'terrain': terrain,
                            'distance': abs(dx) + abs(dy)
                        })
                
                # Check for resources
                if any(res in str(tile_info) for res in ['Gold', 'Gems', 'Wine', 'Silk', 'Spice', 'Wheat', 'Fish']):
                    analysis['resource_tiles'].append({
                        'location': (tile_x, tile_y),
                        'terrain': terrain,
                        'resource': 'present'
                    })
                
                # Check for improvements
                if extras:
                    if any(imp in extras for imp in ['Mine', 'Irrigation', 'Farmland']):
                        analysis['improved_tiles'].append({
                            'location': (tile_x, tile_y),
                            'improvements': extras
                        })
                    if 'Road' in extras or 'Railroad' in extras:
                        analysis['road_tiles'].append((tile_x, tile_y))
                else:
                    analysis['unimproved_tiles'].append({
                        'location': (tile_x, tile_y),
                        'terrain': terrain
                    })
        
        return analysis
    
    @staticmethod
    def analyze_tiles_around_city(city_location: tuple, observations: Dict, work_radius: int = 2) -> List[Dict]:
        """
        Analyze tiles around a city to find improvable tiles for coordination layer.
        
        Args:
            city_location: (x, y) coordinates of the city
            observations: Full observations dict from environment
            work_radius: City work radius (default 2)
        
        Returns:
            List of improvable tiles with their information:
            - location: (x, y)
            - terrain: terrain type
            - improvement_type: 'mine' or 'irrigate'
            - yield_after_improvement: expected yield increase
        """
        x, y = city_location
        improvable_tiles = []
        
        # Get map observations
        map_obs = observations.get('map', {})
        if not map_obs:
            return improvable_tiles
        
        # Analyze tiles in work radius
        for dx in range(-work_radius, work_radius + 1):
            for dy in range(-work_radius, work_radius + 1):
                tile_x, tile_y = x + dx, y + dy
                
                # Skip city center
                if dx == 0 and dy == 0:
                    continue
                
                # Get tile info from map observations
                # Note: map observations structure may vary, need to check actual format
                # For now, return basic structure that can be filled by coordination layer
                tile_info = {
                    'location': (tile_x, tile_y),
                    'distance': abs(dx) + abs(dy),
                    'terrain': 'Unknown',  # Will be filled from actual map data
                    'improvement': None,
                    'improvable': True,
                    'improvement_type': None,
                    'yield_after_improvement': {}
                }
                
                # This is a placeholder - actual implementation needs to access map data
                # The coordination layer will use this structure and fill from actual observations
                improvable_tiles.append(tile_info)
        
        return improvable_tiles
    
    @staticmethod
    def format_tile_analysis_for_prompt(analysis: Dict, focus: str = 'general') -> str:
        """
        Format tile analysis for LLM prompt.
        
        Args:
            analysis: Output from analyze_tiles_around_location
            focus: 'shields', 'food', 'general' - what to emphasize
        """
        text = "\n**NEARBY TILES ANALYSIS:**\n"
        
        if focus == 'shields' or focus == 'general':
            if analysis['mineable_tiles']:
                text += f"\n📍 Mineable tiles (for shields): {len(analysis['mineable_tiles'])}\n"
                # Show closest 3
                sorted_tiles = sorted(analysis['mineable_tiles'], key=lambda t: t['distance'])[:3]
                for tile in sorted_tiles:
                    text += f"  - {tile['location']}: {tile['terrain']} (distance {tile['distance']})\n"
            else:
                text += f"\n⚠️ No mineable tiles nearby\n"
        
        if focus == 'food' or focus == 'general':
            if analysis['irrigatable_tiles']:
                text += f"\n🌾 Irrigatable tiles (for food): {len(analysis['irrigatable_tiles'])}\n"
                sorted_tiles = sorted(analysis['irrigatable_tiles'], key=lambda t: t['distance'])[:3]
                for tile in sorted_tiles:
                    text += f"  - {tile['location']}: {tile['terrain']} (distance {tile['distance']})\n"
            else:
                text += f"\n⚠️ No irrigatable tiles nearby\n"
        
        if analysis['resource_tiles']:
            text += f"\n💎 Resource tiles: {len(analysis['resource_tiles'])}\n"
            for tile in analysis['resource_tiles'][:3]:
                text += f"  - {tile['location']}: {tile['terrain']}\n"
        
        if analysis['improved_tiles']:
            text += f"\n✅ Already improved: {len(analysis['improved_tiles'])} tiles\n"
        
        if analysis['road_tiles']:
            text += f"\n🛤️ Roads: {len(analysis['road_tiles'])} tiles\n"
        
        return text


class SharedBlackboard:
    """
    Shared blackboard for multi-agent coordination.
    
    Design principle: Share FACTS only, no task assignments.
    Each agent reads facts and reasons about coordination independently.
    """
    
    def __init__(self):
        self.unit_states = {}       # unit_name -> state dict (location, activity)
        self.enemy_units = {}       # enemy_unit_name -> state dict (location, unit_type) - CRITICAL for battle tasks!
        self.city_production = {}   # city_name -> what city is producing
        self.city_resources = {}    # city_name -> resource production rates
        self.tile_improvements = {} # (x,y) -> improvement info
        self.city_plans = {}        # city_name -> long-term plan dict
        self.coordination_requests = {}  # target_entity -> list of requests
        self.worker_skills = {}     # unit_type -> skill_content (e.g., 'Trireme' -> skill text, 'Settlers' -> skill text)
        self.turn = 0
    
    def update_turn(self, turn: int):
        """Update current turn number"""
        self.turn = turn
    
    def update_unit_state(self, unit_name: str, state: dict):
        """Update unit state - facts only"""
        self.unit_states[unit_name] = {
            'location': state.get('location', 'unknown'),
            'last_action': state.get('last_action', 'unknown'),
            'unit_type': state.get('unit_type', 'Unknown'),  # Track unit type
            'turn': state.get('turn', self.turn)
        }
    
    def update_city_production(self, city_name: str, producing: str, turns_left: int = None):
        """Update city production - facts only"""
        self.city_production[city_name] = {
            'producing': producing,
            'turns_left': turns_left,
            'turn': self.turn
        }
    
    def update_city_resources(self, city_name: str, food_rate: int, shield_rate: int, trade_rate: int):
        """Update city resource rates - facts only"""
        self.city_resources[city_name] = {
            'food_per_turn': food_rate,
            'shields_per_turn': shield_rate,
            'trade_per_turn': trade_rate,
            'turn': self.turn
        }
    
    def record_tile_improvement(self, location: tuple, improvement_type: str, status: str = 'completed'):
        """Record tile improvement - facts only"""
        self.tile_improvements[location] = {
            'type': improvement_type,
            'status': status,
            'turn': self.turn
        }
    
    def set_city_plan(self, city_name: str, plan: dict):
        """设置城市的长期规划"""
        self.city_plans[city_name] = {
            'goal_item': plan['goal_item'],  # e.g., "Pyramids"
            'estimated_turns': plan['estimated_turns'],  # e.g., 20
            'start_turn': self.turn,
            'reason': plan.get('reason', ''),
            'status': 'active'  # active, completed, cancelled
        }
    
    def get_city_plan(self, city_name: str):
        """获取城市的当前规划"""
        return self.city_plans.get(city_name)
    
    def update_plan_status(self, city_name: str, status: str):
        """更新规划状态"""
        if city_name in self.city_plans:
            self.city_plans[city_name]['status'] = status
    
    def get_coordination_summary(self, for_unit: str = None) -> str:
        """
        Generate factual coordination summary.
        Facts only - no prescriptive hints or task assignments.
        """
        summary = "\n**GAME STATE (from SharedBlackboard):**\n"
        
        # Task-specific information (e.g., destination for transport tasks)
        minitask_info = getattr(self, 'info', {}).get('minitask', {})
        task_type = minitask_info.get('type', '')
        if task_type == 'development_transport':
            summary += "\n**Transport Task Information:**\n"
            # Try to extract destination information from info['llm_info']['message']
            llm_info = getattr(self, 'info', {}).get('llm_info', {})
            scenario_message = llm_info.get('message', '')
            if scenario_message:
                summary += f"  - Scenario message: {scenario_message}\n"
                # Try to extract destination coordinates from message (if mentioned)
                import re
                coord_pattern = r'\((\d+),\s*(\d+)\)'
                coords = re.findall(coord_pattern, scenario_message)
                if coords:
                    summary += f"  - Possible destination coordinates mentioned: {coords}\n"
            
            # Add guidance for finding destination
            summary += "  - **Finding destination**: The destination is a land tile adjacent to coast.\n"
            summary += "    * Check map observations for land tiles (Grassland, Plains, etc.) adjacent to water\n"
            summary += "    * The destination is typically different from where Settlers started\n"
            summary += "    * Look for land tiles that can be reached by moving the Trireme (on water) to adjacent coast tiles\n"
        
        # City Resources
        if self.city_resources:
            summary += "\n**City Production Rates:**\n"
            for city, res in self.city_resources.items():
                summary += f"  - {city}: "
                summary += f"Food {res['food_per_turn']}/turn, "
                summary += f"Shields {res['shields_per_turn']}/turn, "
                summary += f"Trade {res['trade_per_turn']}/turn\n"
        
        # City Production
        if self.city_production:
            summary += "\n**City Current Production:**\n"
            for city, prod in self.city_production.items():
                producing = prod['producing']
                summary += f"  - {city}: {producing}\n"
        
        # CRITICAL: Enemy Units (for battle tasks!)
        if self.enemy_units:
            summary += "\n**ENEMY UNITS (CRITICAL - attack these!):**\n"
            for unit, state in self.enemy_units.items():
                location_str = f"at {state['location']}" if state['location'] != 'unknown' else ""
                unit_type = state.get('unit_type', 'Unknown')
                summary += f"  - {unit} ({unit_type}) {location_str}\n"
        else:
            # Only show "None visible" for battle tasks
            if task_type.startswith('battle_'):
                summary += "\n**ENEMY UNITS:** None visible (explore to find enemies)\n"
        
        # Unit States (Our Units)
        if self.unit_states:
            summary += "\n**Other Units Status:**\n"
            for unit, state in self.unit_states.items():
                if unit == for_unit:
                    continue  # Skip self
                location_str = f"at {state['location']}" if state['location'] != 'unknown' else ""
                unit_type = state.get('unit_type', 'Unknown')
                # CRITICAL: Show transported status for transport tasks
                status_parts = []
                if task_type == 'development_transport':
                    # Check if unit is transported (from observations if available)
                    # Note: We can't directly check observations here, but we can infer from available actions
                    # For now, just show location - transported status will be shown via available actions
                    pass
                summary += f"  - {unit} ({unit_type}) {location_str}\n"
        
        # Coordination Requests (NEW)
        if for_unit:
            requests = self.get_coordination_requests(for_unit)
            # Also check generic requests (e.g., "Settlers (any)")
            unit_type = for_unit.split()[0] if ' ' in for_unit else for_unit
            generic_key = f"{unit_type} (any)"
            generic_requests = self.get_coordination_requests(generic_key)
            
            all_requests = requests + generic_requests
            if all_requests:
                summary += "\n**Coordination Requests (from other entities):**\n"
                for req in all_requests:
                    summary += f"  - {req['requester']} requests: {req['action']}\n"
                    if req.get('reason'):
                        summary += f"    Reason: {req['reason'][:100]}\n"
        
        return summary
    
    def add_coordination_request(self, requester: str, target_entity: str, action: str, reason: str = ""):
        """
        Add a coordination request from one entity to another.
        
        Args:
            requester: Entity making the request (e.g., "city 106")
            target_entity: Entity that should perform the action (e.g., "Settlers 107")
            action: Action to be performed (e.g., "join_city")
            reason: Reason for the request (e.g., "To increase city population")
        """
        if target_entity not in self.coordination_requests:
            self.coordination_requests[target_entity] = []
        
        self.coordination_requests[target_entity].append({
            'requester': requester,
            'action': action,
            'reason': reason,
            'turn': self.turn
        })
    
    def get_coordination_requests(self, target_entity: str) -> list:
        """
        Get coordination requests for a specific entity.
        
        Args:
            target_entity: Entity to get requests for
            
        Returns:
            List of request dicts, or empty list if none
        """
        return self.coordination_requests.get(target_entity, [])
    
    def clear_coordination_request(self, target_entity: str, action: str = None):
        """
        Clear coordination requests for an entity (after action is performed).
        
        Args:
            target_entity: Entity whose requests to clear
            action: Specific action to clear (if None, clear all)
        """
        if target_entity in self.coordination_requests:
            if action:
                self.coordination_requests[target_entity] = [
                    req for req in self.coordination_requests[target_entity]
                    if req['action'] != action
                ]
            else:
                del self.coordination_requests[target_entity]
    
    def clear_old_entries(self, max_age: int = 5):
        """
        Clear entries older than max_age turns.
        
        Args:
            max_age: Maximum age in turns
        """
        current_turn = self.turn
        
        # Clear old unit states
        self.unit_states = {
            k: v for k, v in self.unit_states.items()
            if current_turn - v.get('turn', 0) <= max_age
        }
        
        # Clear old coordination requests
        for target_entity in list(self.coordination_requests.keys()):
            self.coordination_requests[target_entity] = [
                req for req in self.coordination_requests[target_entity]
                if current_turn - req.get('turn', 0) <= max_age
            ]
            if not self.coordination_requests[target_entity]:
                del self.coordination_requests[target_entity]


class IntermediateRewardCalculator:
    """
    Calculate intermediate rewards based on state changes, not just final score.
    This provides immediate feedback to help the agent learn what actions are effective.
    """
    
    def __init__(self):
        self.reward_history = []
    
    def calculate_reward(self, action: str, state_before: dict, state_after: dict, 
                        score_delta: float, task_type: str = None) -> float:
        """
        Calculate reward based on state changes and action type.
        
        Args:
            action: The action taken
            state_before: State before action (dict with production, activity, etc.)
            state_after: State after action
            score_delta: Change in minitask score
            task_type: Type of task (for task-specific rewards)
            
        Returns:
            Reward value (positive for good actions, negative for bad)
        """
        reward = 0.0
        
        # Base reward from score change
        reward += score_delta * 10.0  # Amplify score changes
        
        # City production rewards
        if 'production' in state_before and 'production' in state_after:
            prod_before = state_before['production']
            prod_after = state_after['production']
            
            # Reward for continuing same production
            if prod_before.get('current') == prod_after.get('current'):
                progress_before = prod_before.get('progress', 0)
                progress_after = prod_after.get('progress', 0)
                if progress_after > progress_before:
                    reward += 1.0  # Progress on same item
            else:
                # Penalty for switching production
                if prod_before.get('progress', 0) > 0:
                    reward -= 5.0  # Heavy penalty for wasting progress
        
        # Worker activity rewards
        if 'activity' in state_before and 'activity' in state_after:
            activity_before = state_before.get('activity')
            activity_after = state_after.get('activity')
            
            # Reward for completing activity
            if activity_before != 'idle' and activity_after == 'idle':
                reward += 0.5  # Completed an activity
            
            # Reward for making progress on activity
            progress_before = state_before.get('activity_progress', 0)
            progress_after = state_after.get('activity_progress', 0)
            if progress_after > progress_before:
                reward += 0.2  # Progress on activity
        
        # Task-specific rewards
        if task_type:
            reward += self._get_task_specific_reward(action, task_type, state_before, state_after)
        
        # Record reward
        self.reward_history.append(reward)
        
        return reward
    
    def _get_task_specific_reward(self, action: str, task_type: str, 
                                  state_before: dict, state_after: dict) -> float:
        """Get task-specific reward bonuses"""
        reward = 0.0
        
        if 'infrastructure' in task_type.lower():
            # Reward infrastructure building actions
            if any(keyword in action.lower() for keyword in ['mine', 'road', 'irrigate', 'cultivate', 'plant']):
                reward += 0.3
            
            # Reward producing infrastructure buildings
            if 'production' in state_after:
                producing = state_after['production'].get('current', '')
                if any(building in producing.lower() for building in ['barracks', 'granary', 'library', 'temple', 'marketplace']):
                    reward += 0.5
        
        elif 'city' in task_type.lower() and 'build' in task_type.lower():
            # Reward moving towards good locations
            if 'move' in action.lower():
                reward += 0.1
            
            # Big reward for building city
            if 'build city' in action.lower():
                reward += 5.0
        
        elif 'wonder' in task_type.lower():
            # Reward continuing Wonder production
            if 'production' in state_after:
                producing = state_after['production'].get('current', '')
                if 'wonder' in producing.lower() or any(wonder in producing.lower() for wonder in ['pyramids', 'hanging gardens', 'colossus', 'lighthouse', 'great library']):
                    reward += 1.0
        
        return reward
    
    def get_average_reward(self, last_n: int = 10) -> float:
        """Get average reward over last N actions"""
        if not self.reward_history:
            return 0.0
        recent = self.reward_history[-last_n:]
        return sum(recent) / len(recent)


# StrategicPlanner removed (2026-01): superseded by Advisor long-term plan + Task Contracts.


class GameStateProvider:
    """
    Provides comprehensive game state information for LLM reasoning.
    
    Design principle: ONLY provide facts, DO NOT assign tasks or prescribe actions.
    Let the LLM reason about what to do based on game rules and state.
    """
    
    def __init__(self):
        self.city_resources = {}   # city_name -> resource rates
        self.city_production = {}  # city_name -> what's being produced
        self.city_locations = {}   # city_name -> (x, y) coordinates
        self.unit_locations = {}   # unit_name -> (x, y) coordinates
    
    def update_state(self, units: dict, cities: dict, observations: dict, info: dict):
        """
        Extract and store game state information.
        Only collects facts, no task assignment.
        """
        self._extract_city_info(cities, observations, info)
        self._extract_unit_info(units, observations, info)
    
    # Backward compatibility alias
    def coordinate_actions(self, strategy: dict, units: dict, cities: dict,
                          blackboard, observations: dict, info: dict) -> dict:
        """Backward compatible interface - just updates state, returns empty assignments"""
        self.update_state(units, cities, observations, info)
        return {}  # No task assignment - let LLM decide
    
    def _extract_city_info(self, cities: dict, observations: dict, info: dict):
        """Extract city information - facts only, no analysis"""
        self.city_resources = {}
        self.city_production = {}
        self.city_locations = {}
        
        for city_name, city_info in cities.items():
            city_id = city_info.get('id')
            
            # Get city location
            city_location = city_info.get('location', None)
            if city_location:
                self.city_locations[city_name] = city_location
            
            # Get city observations
            city_obs = None
            if 'city' in observations:
                if city_id in observations['city']:
                    city_obs = observations['city'][city_id]
                elif str(city_id) in observations['city']:
                    city_obs = observations['city'][str(city_id)]
            
            # Also try from llm_info
            if city_obs is None and 'llm_info' in info:
                for cid, cinfo in info['llm_info'].get('city', {}).items():
                    if str(cid) == str(city_id) or cid == city_id:
                        city_obs = cinfo.get('observations', {})
                        if not city_location:
                            city_location = cinfo.get('location', None)
                            if city_location:
                                self.city_locations[city_name] = city_location
                        break
            
            if city_obs:
                self.city_resources[city_name] = {
                    'shield_rate': city_obs.get('prod_output', 0),
                    'food_rate': city_obs.get('food_prod', 0),
                    'trade_rate': city_obs.get('trade_prod', 0)
                }
                self.city_production[city_name] = city_obs.get('producing', 'NOTHING')
    
    def _extract_unit_info(self, units: dict, observations: dict, info: dict):
        """Extract unit information - facts only"""
        self.unit_locations = {}
        for unit_name, unit_info in units.items():
            x = unit_info.get('x', 0)
            y = unit_info.get('y', 0)
            self.unit_locations[unit_name] = (x, y)
    
    def get_state_summary(self, unit_name: str = None) -> str:
        """
        Generate a factual summary of game state.
        No task assignment, no prescriptive hints - just facts.
        """
        summary = "\n**CURRENT GAME STATE:**\n"
        
        # CRITICAL: Show current unit's location first
        if self.unit_locations and unit_name and unit_name in self.unit_locations:
            current_loc = self.unit_locations[unit_name]
            summary += f"\n**Your Location:** ({current_loc[0]}, {current_loc[1]})\n"
        
        # City locations
        if self.city_locations:
            summary += "\n**Cities:**\n"
            for city_name, loc in self.city_locations.items():
                summary += f"  - {city_name} at ({loc[0]}, {loc[1]})"
                if city_name in self.city_resources:
                    res = self.city_resources[city_name]
                    summary += f": {res['shield_rate']} shields/turn, {res['food_rate']} food/turn"
                if city_name in self.city_production:
                    summary += f", producing {self.city_production[city_name]}"
                summary += "\n"
        
        # Unit locations
        if self.unit_locations and unit_name:
            summary += "\n**Other Units:**\n"
            for name, loc in self.unit_locations.items():
                if name != unit_name:
                    summary += f"  - {name} at ({loc[0]}, {loc[1]})\n"
        
        return summary
    
    # Backward compatibility alias
    def get_task_hint(self, unit_name: str) -> str:
        """Backward compatible - now returns factual summary instead of prescriptive hints"""
        return self.get_state_summary(unit_name)


class MastabaAgent(BaseLangAgent):
    def __init__(
            self,
            use_entity_individual_prompt: bool = INDIVIDUAL_PROMPT_DEFAULT,
            **kwargs):
        
        self.use_entity_individual_prompt = use_entity_individual_prompt
        # Filter out unsupported kwargs for parent class
        parent_kwargs = {k: v for k, v in kwargs.items() if k not in ['use_tot_mapper', 'use_index_selection']}
        super().__init__(**parent_kwargs)

    def initialize_workers(self):
        self.strategy_maker = MastabaWorker(role="advisor", ctrl_type="advisor", actor_id=0)
        self.strategy_maker.name = "Advisor"
        self.workers = {}
        self.task_type = "general gameplay"  # Default task type
        
        # Shared blackboard for coordination
        self.blackboard = SharedBlackboard()
        
        # Intermediate reward calculator
        self.reward_calculator = IntermediateRewardCalculator()
        
        # StrategicPlanner removed: we use Advisor long-term plan instead
        self.strategic_planner = None
        
        # Game state provider (provides facts for LLM reasoning)
        self.game_state_provider = GameStateProvider()
        # Backward compatibility alias
        self.tactical_coordinator = self.game_state_provider
        
        # Skills loader
        self.skills_loader = SkillsLoader()
        
        # Failure trajectory collection and reflection
        self.failed_trajectories = []
        self.reflection_map = []
        self.max_reflection_trajectories = 3  # Maximum number of trajectories to use for reflection
        # Import reflection config
        try:
            from config import ENABLE_REFLECTION_ON_SUCCESS
            self.enable_reflection_on_success = ENABLE_REFLECTION_ON_SUCCESS
        except ImportError:
            self.enable_reflection_on_success = False
        
        # Long-term planning removed - not needed for current tasks
    
    def process_observations_and_info(self, observations, info):
        """Override to extract task information and check for task completion"""
        super().process_observations_and_info(observations, info)
        # Extract task type from info (if it's a minitask)
        minitask_info = info.get('minitask', {})
        if minitask_info:
            # Try to get task type description from environment
            self.task_type = self._get_task_description(minitask_info)
            
            # Check if task has ended and collect trajectories
            status = minitask_info.get('status', 0)
            if status == 1:  # Task ended
                self.collect_all_trajectories_on_task_end(info)
    
    def _get_task_description(self, minitask_info):
        """Generate human-readable task description from task information"""
        # Task type to description mapping
        task_descriptions = {
            'development_build_city': 'Build a city in a good location with nearby resources',
            'development_citytile_wonder': 'Build a Wonder (like Pyramids, Eiffel Tower) in your city',
            'development_transport': 'Transport a Settler unit to the destination using a Trireme',
            'development_build_infra': 'Build infrastructure improvements (like Barracks, Granary) in your cities to enhance production and growth',
            'battle_ancient_era': 'Win a battle in the Ancient Era',
            'battle_industry_era': 'Win a battle in the Industrial Era',
            'battle_info_era': 'Win a battle in the Information Era',
        }
        
        # Try to extract task type from environment (set by run_minitask.py)
        import os
        task_type = os.environ.get('MINITASK_TYPE', '')
        
        # Also try to get from minitask_info directly
        if not task_type:
            task_type = minitask_info.get('type', '')
        
        if task_type and task_type in task_descriptions:
            return task_descriptions[task_type]
        
        # If unable to get, return generic description (but don't use goal as description)
        return "Complete the assigned minitask"

    def add_entity(self, entity_type, entity_id):

        if self.use_entity_individual_prompt and hasattr(self, 'info') and 'llm_info' in self.info:
            name = self.info['llm_info'][entity_type][entity_id]['name']
            name_first_part = name.split(" ")[0]

            prompt_prefix = PROMPT_SOLUTIONS[name_first_part]
        else:
            prompt_prefix = PROMPT_SOLUTIONS['vanilla']
        
        worker = MastabaWorker(ctrl_type=entity_type,
                              actor_id=entity_id,
                              prompt_prefix=prompt_prefix)
        
        # Update worker.name from info if available (only if info is already set)
        if hasattr(self, 'info') and 'llm_info' in self.info:
            if entity_type in self.info['llm_info'] and entity_id in self.info['llm_info'].get(entity_type, {}):
                actor_name = self.info['llm_info'][entity_type][entity_id].get('name', '')
                if actor_name:
                    worker.name = actor_name
                    worker.unit_name = actor_name
        
        self.workers[(entity_type, entity_id)] = worker

    def _get_city_producing_with_fallback(self, city_id, city_obs, city_name):
        """
        Get city production status with multiple fallback sources.
        
        Priority:
        1. Direct 'producing' field from observations
        2. Check production_kind and production_value (CRITICAL: production_kind >= 0 means city HAS selected production!)
        3. Check Blackboard history (ONLY if production_kind = -1, meaning city hasn't selected production yet)
        
        Returns:
            str: Production item name (e.g., 'Settlers', 'Barracks', 'NOTHING')
        """
        # Priority 1: Direct producing field
        producing = city_obs.get('producing', 'NOTHING')
        
        # Priority 2: Check production_kind and production_value FIRST
        # CRITICAL: If production_kind >= 0, city HAS selected production, even if producing string is NOTHING
        production_kind = city_obs.get('production_kind', -1)
        production_value = city_obs.get('production_value', -1)
        
        if production_kind >= 0 and production_value >= 0:
            # City has selected production! Get from llm_info which has the actual name
            if hasattr(self, 'info') and self.info and 'llm_info' in self.info:
                llm_cities = self.info['llm_info'].get('city', {})
                # Try both int and str keys
                city_info = llm_cities.get(city_id) or llm_cities.get(str(city_id))
                if city_info:
                    city_obs_llm = city_info.get('observations', {})
                    producing_llm = city_obs_llm.get('producing', 'NOTHING')
                    if producing_llm != 'NOTHING' and producing_llm:
                        return producing_llm
        
        # If producing is NOTHING and production_kind is invalid, try fallback methods
        if (producing == 'NOTHING' or not producing) and production_kind < 0:
            # Priority 3: Check Blackboard history
            # ONLY use Blackboard if production_kind = -1 (city hasn't selected production yet)
            # This handles the case where city just switched production but observation hasn't updated
            if hasattr(self, 'blackboard') and self.blackboard:
                if city_name in self.blackboard.city_production:
                    last_production = self.blackboard.city_production[city_name]
                    last_producing = last_production.get('producing', 'NOTHING')
                    last_turn = last_production.get('turn', -1)
                    current_turn = self.info.get('turn', -1) if hasattr(self, 'info') and self.info else -1
                    
                    # Only use Blackboard if we're in the same or next turn and shields/turn is 0
                    # This means city might have just selected production but observation hasn't updated
                    if (last_producing != 'NOTHING' and 
                        last_turn >= 0 and 
                        (current_turn == -1 or current_turn <= last_turn + 1) and
                        city_obs.get('prod_output', 0) == 0):
                        # Return the last production (city likely just selected it)
                        return last_producing
        
        return producing
    
    def _select_advisor_skill_by_phase(self) -> str:
        """
        Select appropriate minitask advisor skill based on current game phase.
        
        Returns:
            Skill type name (e.g., 'development_build_city', 'development_build_infra', etc.)
        """
        # Extract current game state
        cities = self.observations.get('city', {})
        units = self.observations.get('unit', {})
        others_units = self.observations.get('others_unit', {})
        
        num_cities = len(cities)
        num_enemies = len(others_units)
        
        # Check if cities are producing infrastructure
        cities_producing_infra = False
        has_large_cities = False  # Cities with size >= 3
        for city_id, city_obs in cities.items():
            producing = city_obs.get('producing', '').lower()
            city_size = city_obs.get('size', 1)
            
            # Check if producing infrastructure
            if any(building in producing for building in ['barracks', 'granary', 'library', 'temple', 'marketplace', 'wonder']):
                cities_producing_infra = True
            
            # Check if city is large enough (size 3+)
            if city_size >= 3:
                has_large_cities = True
        
        # Check if we have Settlers that can build cities
        has_settlers = False
        for unit_id, unit_obs in units.items():
            unit_type = unit_obs.get('type', '').lower()
            if 'settler' in unit_type:
                has_settlers = True
                break
        
        # Phase selection logic:
        # 1. If enemies present → battle skills
        if num_enemies > 0:
            # Determine era based on units (simplified - can be enhanced)
            return 'battle_ancient_era'  # Default to ancient era, can be enhanced
        
        # 2. If no cities → build city
        if num_cities == 0:
            if has_settlers:
                return 'development_build_city'
            else:
                return 'development_build_city'  # Still try to build
        
        # 3. If cities exist:
        #    - Always consider both infrastructure AND expansion
        #    - If we have Settlers that can build cities, prioritize expansion (but still guide infrastructure)
        #    - If no Settlers or all Settlers busy, focus on infrastructure
        if num_cities > 0:
            # If we have Settlers that can potentially build cities, use infrastructure skill
            # (it now includes expansion guidance)
            # Even if no Settlers, use infrastructure skill to guide existing cities
            return 'development_build_infra'
        
        # 4. Default: continue with infrastructure (which now includes expansion guidance)
        return 'development_build_infra'  # Default to infrastructure building (with expansion)
    
    def get_advisor_input_prompt(self, obs, info, selected_skill_type=None):
        """
        Generate input prompt for advisor.
        """
        unit_num = len(info['llm_info'].get('unit', {}))
        
        city_num = len(self.observations.get('city', {}))
        if city_num == 0:  # Fallback to llm_info if observations empty
            city_num = len(info['llm_info'].get('city', {}))
        
        player_num = len(obs['player'])
        enemy_num = player_num - 1
        
        # Get task information (if available)
        minitask_info = info.get('minitask', {})
        task_goal = minitask_info.get('mini_goal', 'N/A')
        task_score = minitask_info.get('mini_score', 'N/A')
        task_type = getattr(self, 'task_type', 'general gameplay')
        
        # CRITICAL: Get actual task type (e.g., 'development_transport') for skill loading
        # self.task_type is a description, not the type identifier
        actual_task_type = minitask_info.get('type', '') if minitask_info else ''
        
        # Debug: Check what we got
        if not actual_task_type:
            # Try to get from environment variable (set by run_minitask.py)
            import os
            actual_task_type = os.environ.get('MINITASK_TYPE', '')
            if actual_task_type:
                print(f'[Advisor Skill] Got task type from env: {actual_task_type}', flush=True)
        
        # If still no type, try to reverse lookup from description
        if not actual_task_type or actual_task_type == task_type:
            # Reverse lookup: if task_type is a description, find the corresponding type
            task_descriptions = {
                'development_build_city': 'Build a city in a good location with nearby resources',
                'development_citytile_wonder': 'Build a Wonder (like Pyramids, Eiffel Tower) in your city',
                'development_transport': 'Transport a Settler unit to the destination using a Trireme',
                'development_build_infra': 'Build infrastructure improvements (like Barracks, Granary) in your cities to enhance production and growth',
                'battle_ancient_era': 'Win a battle in the Ancient Era',
                'battle_industry_era': 'Win a battle in the Industrial Era',
                'battle_info_era': 'Win a battle in the Information Era',
            }
            # Reverse lookup: find type by description
            for type_key, description in task_descriptions.items():
                if task_type == description or task_type.startswith(description[:30]):
                    actual_task_type = type_key
                    print(f'[Advisor Skill] Reverse lookup: {task_type} -> {actual_task_type}', flush=True)
                    break
        
        # Final fallback: if still no type, don't use description as type
        if not actual_task_type or actual_task_type == task_type:
            actual_task_type = ''  # Don't use description as type
        
        # Extract player info
        player_info = obs['player'][0] if obs.get('player') else {}
        player_gold = player_info.get('gold', 0)
        player_score = player_info.get('score', 0)
        
        # Extract city resource status (CRITICAL for infrastructure tasks!)
        # Use self.observations['city'] to get ALL cities, not just those with actions
        city_resource_status = []
        all_cities = self.observations.get('city', {})
        for city_id, city_obs in all_cities.items():
            city_name = f"city {city_id}"
            
            # Extract resource production rates
            food_rate = city_obs.get('food_prod', 0)
            shield_rate = city_obs.get('prod_output', 0)
            trade_rate = city_obs.get('trade_prod', 0)
            
            # IMPROVED: Get producing status with fallback logic
            producing = self._get_city_producing_with_fallback(city_id, city_obs, city_name)
            
            # Extract city size (CRITICAL for deciding whether to produce Settlers or buildings!)
            city_size = city_obs.get('size', 1)
            
            # CRITICAL: Add production history to detect infinite loops
            production_history = ""
            if hasattr(self, 'blackboard') and self.blackboard and city_name in self.blackboard.city_production:
                prod_info = self.blackboard.city_production[city_name]
                last_producing = prod_info.get('producing', 'NOTHING')
                last_turn = prod_info.get('turn', -1)
                current_turn = self.info.get('turn', -1) if hasattr(self, 'info') and self.info else -1
                
                # Calculate how many turns city has been producing Settlers
                if last_producing == 'Settlers' and last_turn >= 0 and current_turn >= 0:
                    turns_producing_settlers = current_turn - last_turn + 1
                    if turns_producing_settlers >= 3:  # If producing Settlers for 3+ turns
                        production_history = f" ⚠️ WARNING: Has been producing Settlers for {turns_producing_settlers} turns! Switch to Barracks NOW!"
            
            # Check if city has available actions in llm_info
            city_has_actions = False
            if 'llm_info' in self.info and 'city' in self.info['llm_info']:
                city_llm_info = self.info['llm_info']['city']
                # Try both int and str keys
                if city_id in city_llm_info or str(city_id) in city_llm_info:
                    city_info = city_llm_info.get(city_id) or city_llm_info.get(str(city_id))
                    if city_info:
                        available_actions = city_info.get('available_actions', [])
                        if available_actions and len(available_actions) > 0:
                            city_has_actions = True
            
            # Extract specialists info (if available)
            specialists_info = ""
            if 'specialists' in city_obs:
                specialists = city_obs.get('specialists', [])
                total_specialists = sum(specialists) if isinstance(specialists, list) else 0
                if total_specialists > 0:
                    specialists_info = f", {total_specialists} free citizen(s) available"
                else:
                    specialists_info = ", NO free citizens (all working tiles)"
            
            status_line = f"  - {city_name} (Size {city_size}): "
            status_line += f"Food {food_rate}/turn, Shields {shield_rate}/turn, Trade {trade_rate}/turn"
            if shield_rate == 0:
                status_line += " ⚠️ STALLED! (Cannot produce anything!)"
            status_line += f", Producing: {producing}"
            status_line += specialists_info
            if not city_has_actions:
                status_line += " ⚠️ NO ACTIONS AVAILABLE (city is producing and all citizens are working tiles - cannot switch production or work more tiles until production completes or city grows)"
            if production_history:
                status_line += production_history
            city_resource_status.append(status_line)
        
        city_resources_text = "\n".join(city_resource_status) if city_resource_status else "  (No cities)"

        # Load selected advisor skill (if provided) or show skills index
        skills_index_text = ""
        if selected_skill_type and self.skills_loader:
            # Load the selected skill directly
            skill_content = self.skills_loader.load_advisor_skill(selected_skill_type)
            if skill_content:
                skills_index_text = f"\n**Selected Strategic Skill: {selected_skill_type}**\n\n{skill_content}\n"
                print(f'[Advisor] Loaded skill: {selected_skill_type} ({len(skill_content)} chars)', flush=True)
            else:
                # Fallback to skills index if selected skill not found
                skills_index = self.skills_loader.get_skill_index()
                advisor_skills_list = skills_index.get('advisor', [])
                if advisor_skills_list:
                    skills_index_text = f"\n**Note: Selected skill '{selected_skill_type}' not found. Available skills:**\n"
                    for skill_name in advisor_skills_list[:5]:  # Show first 5
                        skills_index_text += f"  - {skill_name}\n"
        else:
            # No skill selected - show skills index for Advisor to choose
            skills_index = self.skills_loader.get_skill_index()
            advisor_skills_list = skills_index.get('advisor', [])
            
            # Build skills index text (Goal + brief Strategy to help Advisor select)
            if advisor_skills_list:
                skills_index_text = "\n**Available Strategic Skills (select the most relevant based on task goal and current state):**\n"
                for skill_name in advisor_skills_list:
                    # Load skill to extract goal and strategy summary
                    skill_content = self.skills_loader.load_advisor_skill(skill_name)
                    if skill_content:
                        lines = skill_content.split('\n')
                        goal_line = ""
                        strategy_lines = []
                        in_strategy = False
                        
                        for i, line in enumerate(lines[:20]):  # Check first 20 lines
                            line_stripped = line.strip()
                            if line_stripped.startswith('Goal:'):
                                goal_line = line_stripped
                            elif line_stripped.startswith('**Correct Flow:**') or line_stripped.startswith('Strategy:'):
                                in_strategy = True
                                if line_stripped.startswith('Strategy:'):
                                    strategy_lines.append(line_stripped)
                            elif in_strategy and line_stripped and not line_stripped.startswith('**'):
                                # Collect first few strategy points
                                if len(strategy_lines) < 3:
                                    strategy_lines.append(line_stripped)
                                else:
                                    break
                        
                        if goal_line:
                            skills_index_text += f"\n**{skill_name}:**\n"
                            skills_index_text += f"  {goal_line}\n"
                            if strategy_lines:
                                skills_index_text += f"  Strategy: {' '.join(strategy_lines[:2])}\n"  # First 2 strategy points
                    else:
                        skills_index_text += f"\n**{skill_name}:** (skill file not found)\n"
                
                skills_index_text += "\n**Instructions:** Review the task goal above and current game state. Select the most relevant skill and reference its strategy when generating advice. If no skill matches, provide general strategic direction.\n"

        # CRITICAL: Extract and format global state for Advisor (units, cities, enemy locations, etc.)
        global_state = self._extract_global_state()
        global_state_text = self._format_global_state_for_advisor(global_state)
        
        # Add global state to skills_index_text so it appears in the prompt
        skills_index_text = global_state_text + "\n\n" + skills_index_text

        prompt = self.strategy_maker.prompt_handler.advisor_advise(
            player_info=player_info,
            player_gold=player_gold,
            player_score=player_score,
            unit_num=unit_num,
            city_num=city_num,
            enemy_num=enemy_num,
            task_type=task_type,
            task_goal=task_goal,
            task_score=task_score,
            city_resources=city_resources_text,
            skills_index=skills_index_text,
            all_advisor_skills="")  # Empty - Advisor selects from index, we don't load all content to save tokens
        return prompt
    
    # ============================================================================
    # Observation Layer: Extract and format game state for different components
    # ============================================================================
    
    def _extract_global_state(self) -> Dict:
        """
        Extract global game state for Advisor and Coordination layer.
        
        Returns:
            Dict with:
            - cities: Dict of city states
            - units: Dict of unit states (our units)
            - enemy_units: Dict of enemy unit states (CRITICAL for battle tasks!)
            - task: Task state
        """
        global_state = {
            'cities': {},
            'units': {},
            'enemy_units': {},  # NEW: Separate enemy units
            'task': None
        }
        
        # Get my player ID (assume player 0 is us, or get from observations)
        my_player_id = 0  # Default to 0, can be updated if needed
        if self.observations.get('player'):
            # Player 0 is typically our player
            my_player_id = 0
        
        # Extract all cities
        all_cities = self.observations.get('city', {})
        for city_id, city_obs in all_cities.items():
            city_name = f"city {city_id}"
            city_state = CityStateExtractor.extract_city_state(city_obs)
            global_state['cities'][city_name] = city_state
        
        # Extract all units and separate ours from enemies
        all_units = self.observations.get('unit', {})
        others_units = self.observations.get('others_unit', {})  # CRITICAL: Enemy units might be here!
        
        # Process all units and check owner to separate enemies
        for unit_id, unit_obs in all_units.items():
            # Extract owner - handle different formats (int, list, numpy array)
            unit_owner = unit_obs.get('owner', 0)
            if isinstance(unit_owner, (list, tuple, np.ndarray)) and len(unit_owner) > 0:
                unit_owner = int(unit_owner[0]) if hasattr(unit_owner[0], '__int__') else unit_owner[0]
            elif isinstance(unit_owner, np.ndarray):
                unit_owner = int(unit_owner.item()) if unit_owner.size > 0 else 0
            else:
                try:
                    unit_owner = int(unit_owner)
                except:
                    unit_owner = 0
            
            unit_state = UnitStateExtractor.extract_unit_state(unit_obs)
            unit_name = unit_state['name']
            
            if unit_owner != my_player_id:
                # This is an enemy unit!
                global_state['enemy_units'][unit_name] = unit_state
            else:
                # Our unit
                global_state['units'][unit_name] = unit_state
        
        # Also process enemy/others units if available (CRITICAL for battle tasks!)
        for unit_id, unit_obs in others_units.items():
            unit_state = UnitStateExtractor.extract_unit_state(unit_obs)
            unit_name = unit_state['name']
            global_state['enemy_units'][unit_name] = unit_state
        
        # Extract task state
        minitask_info = self.info.get('minitask', {})
        if minitask_info:
            global_state['task'] = TaskStateExtractor.extract_task_state(
                minitask_info, 
                self.turn
            )
        
        return global_state
    
    def _format_global_state_for_advisor(self, global_state: Dict) -> str:
        """
        Format global state for Advisor (natural language description).
        
        Args:
            global_state: Output from _extract_global_state()
        
        Returns:
            Formatted text for Advisor prompt
        """
        text = "**GLOBAL GAME STATE:**\n\n"
        
        # Cities information
        text += "**Cities:**\n"
        for city_name, city_state in global_state['cities'].items():
            text += CityStateExtractor.format_city_state_for_prompt(city_state)
        
        # Our units information
        text += "\n**Our Units:**\n"
        for unit_name, unit_state in global_state['units'].items():
            text += UnitStateExtractor.format_unit_state_for_prompt(unit_state, include_capabilities=True)
        
        # CRITICAL: Enemy units information (for battle tasks!)
        if global_state.get('enemy_units'):
            text += "\n**ENEMY UNITS (CRITICAL - provide their locations to our units!):**\n"
            for unit_name, unit_state in global_state['enemy_units'].items():
                text += UnitStateExtractor.format_unit_state_for_prompt(unit_state, include_capabilities=True)
        else:
            text += "\n**ENEMY UNITS:** None visible (explore to find enemies)\n"
        
        # Task information
        if global_state['task']:
            text += TaskStateExtractor.format_task_state_for_prompt(global_state['task'])
        
        return text
    
    def _format_state_for_coordinator(self, global_state: Dict) -> Dict:
        """
        Format state for Coordination layer (structured data).
        
        Args:
            global_state: Output from _extract_global_state()
        
        Returns:
            Structured dict for coordination layer
        """
        coordinator_state = {
            'cities': {},
            'units': {},
            'tiles_around_cities': {}
        }
        
        # Format cities (simplified for coordination)
        for city_name, city_state in global_state['cities'].items():
            coordinator_state['cities'][city_name] = {
                'location': city_state['location'],
                'resources': city_state['resources'],
                'production': city_state['production'],
                'work_radius': 2  # City work radius
            }
            
            # Analyze tiles around city (placeholder - will be filled by coordination layer)
            coordinator_state['tiles_around_cities'][city_name] = []
        
        # Format units (simplified for coordination)
        for unit_name, unit_state in global_state['units'].items():
            coordinator_state['units'][unit_name] = {
                'location': unit_state['location'],
                'type': unit_state['type'],
                'capabilities': unit_state['capabilities']
            }
        
        return coordinator_state

    def get_infotiles_around_actor(self, x: int, y: int, max_radius: int):
        ret_observation_tiles = []
        for radius in range(1, max_radius + 1):
            ret_observation_tiles.append([])
            for direction in ['North', 'East', 'South', 'West']:
                try:
                    ret_observation_tiles[-1].append(
                        self.observations['minimap'][x +
                                                    (radius if direction == 'East'
                                                     else -radius if direction == 'West'
                                                     else 0)][y +
                                                               (radius if direction == 'North'
                                                                else -radius if direction == 'South'
                                                                else 0)])
                except (KeyError, IndexError):
                    ret_observation_tiles[-1].append(None)

            for direction in ['NorthEast', 'SouthEast', 'SouthWest', 'NorthWest']:
                try:
                    ret_observation_tiles[-1].append(
                        self.observations['minimap'][x +
                                                    (radius if direction in ['NorthEast', 'SouthEast']
                                                     else -radius)][y +
                                                                    (radius if direction in ['NorthEast', 'NorthWest']
                                                                     else -radius)])
                except (KeyError, IndexError):
                    ret_observation_tiles[-1].append(None)
        return ret_observation_tiles

    def _format_actions_as_indexed_list(self, actions):
        """Format action list as indexed list"""
        indexed_actions = []
        for idx, action in enumerate(actions, start=1):
            indexed_actions.append(f"[{idx}] {action}")
        return '\n'.join(indexed_actions)
    
    def _extract_production_progress(self, actor_dict, producing, available_actions=None):
        """
        Extract production progress information for cities using CityStateExtractor.
        This is CRITICAL for infrastructure tasks - LLM needs to see progress!
        """
        if producing == 'NOTHING' or not producing:
            return ""
        
        # Get city ID to access full observations
        actor_name = actor_dict.get('name', '')
        city_id = int(actor_name.split()[-1]) if actor_name.split()[-1].isdigit() else None
        
        if city_id is None or not hasattr(self, 'observations') or 'city' not in self.observations:
            return f"\nThis city is producing {producing}."
        
        city_obs = self.observations['city'].get(city_id, {})
        
        # Use CityStateExtractor to get structured state
        city_state = CityStateExtractor.extract_city_state(city_obs)
        
        shield_stock = city_state['production']['progress']
        shield_surplus = city_state['production']['per_turn']
        city_size = city_state['size']
        
        # Classify production type
        buildings = ['Barracks', 'Granary', 'Temple', 'Library', 'Marketplace', 
                    'Aqueduct', 'City Walls', 'Palace', 'Courthouse', 'University']
        units = ['Warriors', 'Settlers', 'Phalanx', 'Legion', 'Musketeers', 
                'Riflemen', 'Workers', 'Trireme', 'Caravel', 'Frigate']
        
        is_building = producing in buildings
        is_unit = producing in units
        production_type = "BUILDING (infrastructure)" if is_building else ("UNIT (not infrastructure)" if is_unit else "OTHER")
        
        # Estimate total cost
        cost_estimates = {
            'Barracks': 30, 'Granary': 60, 'Temple': 40, 'Library': 80,
            'Marketplace': 80, 'Aqueduct': 80, 'City Walls': 60,
            'Settlers': 40, 'Warriors': 10, 'Phalanx': 20, 'Legion': 40
        }
        estimated_cost = cost_estimates.get(producing, 50)
        
        # Calculate turns left
        if shield_surplus > 0:
            turns_left = max(1, (estimated_cost - shield_stock + shield_surplus - 1) // shield_surplus)
        else:
            turns_left = 999
        
        # Format the information with clear type indication
        progress_info = f"\n**CURRENTLY PRODUCING:** {producing} - {production_type}"
        progress_info += f"\n**PROGRESS:** {shield_stock}/{estimated_cost} shields"
        if shield_surplus > 0:
            progress_info += f", +{shield_surplus}/turn, ~{turns_left} turns left"
        else:
            progress_info += f", +0/turn, STALLED!"
        
        # Add resource info
        progress_info += f"\n**CITY RESOURCES:** Food +{city_state['resources']['food_surplus']}, "
        progress_info += f"Shields +{shield_surplus}, Trade +{city_state['resources']['trade_surplus']}"
        
        # Check if city_work is available (CRITICAL for stalled production)
        has_city_work = False
        if available_actions:
            has_city_work = any('city_work' in str(action).lower() for action in available_actions)
        
        # Add critical warnings based on task and progress
        task_type = getattr(self, 'task_type', '')
        
        if 'infrastructure' in task_type.lower() or 'wonder' in task_type.lower():
            if shield_surplus == 0 and city_size == 1:
                # Production stalled, size 1, check if city_work is available
                if not has_city_work:
                    progress_info += f"\n\n🔍 **CRITICAL SITUATION:** Production is stalled (0 shields/turn) and `city_work` is NOT available!"
                    progress_info += f"\n   - City size is {city_size} (only working city center)"
                    progress_info += f"\n   - No free citizens (specialists) available for `city_work`"
                    progress_info += f"\n   - **Think about indirect methods to increase production**"
                    progress_info += f"\n   - Consider: What actions are available? Can any of them eventually lead to increased production?"
        
        if 'infrastructure' in task_type.lower():
            if is_unit:
                progress_info += f"\n\n⚠️⚠️⚠️ WARNING: {producing} is a UNIT, not a building!"
                progress_info += f"\n⚠️⚠️⚠️ For infrastructure task, you MUST produce BUILDINGS (Barracks, Granary, etc.)!"
                if shield_stock == 0:
                    progress_info += f"\n✓ Good news: No progress yet (0 shields), so you can switch to a building without losing anything!"
            elif is_building:
                if shield_stock > 0:
                    progress_info += f"\n\n✓ GOOD: {producing} is a BUILDING (correct for infrastructure task)"
                    progress_info += f"\n⚠️ CRITICAL: You have {shield_stock} shields invested! DON'T SWITCH or you'll lose all progress!"
                else:
                    progress_info += f"\n\n✓ GOOD: {producing} is a BUILDING (correct for infrastructure task)"
                    progress_info += f"\n✓ No progress yet (0 shields), continue with this building!"
        elif 'wonder' in task_type.lower():
            if shield_stock > 0:
                progress_info += f"\n\n⚠️ CRITICAL: You have {shield_stock} shields invested! Switching production will LOSE ALL PROGRESS!"
        
        return progress_info

    def get_zoom_out_obs(self, actor_dict):
        """
        Get zoomed-out observation around the actor.
        Baseline uses actor_dict['observations']['upper_map'] directly.
        """
        # Try to get from actor_dict first (this is what baseline does)
        if 'observations' in actor_dict and 'upper_map' in actor_dict['observations']:
            return actor_dict['observations']['upper_map']
        
        # Fallback: compute from minimap if available
        tile_info = actor_dict.get('observations', {}).get('tile')
        if not tile_info:
            return []
        
        actor_tile_x, actor_tile_y = tile_info.get('x', 0), tile_info.get('y', 0)
        if actor_tile_x == 0 and actor_tile_y == 0:
            return []
        
        zoom_out_obs = self.get_infotiles_around_actor(
            actor_tile_x, actor_tile_y, 1)
        return zoom_out_obs

    def get_zoom_in_obs(self, actor_dict):
        """
        Get zoomed-in observation around the actor.
        Baseline uses actor_dict['observations']['minimap'] directly.
        """
        # Try to get from actor_dict first (this is what baseline does)
        if 'observations' in actor_dict and 'minimap' in actor_dict['observations']:
            return actor_dict['observations']['minimap']
        
        # Fallback: compute from minimap if available
        tile_info = actor_dict.get('observations', {}).get('tile')
        if not tile_info:
            return []
        
        actor_tile_x, actor_tile_y = tile_info.get('x', 0), tile_info.get('y', 0)
        if actor_tile_x == 0 and actor_tile_y == 0:
            return []
        
        zoom_in_obs = self.get_infotiles_around_actor(
            actor_tile_x, actor_tile_y, 2)
        return zoom_in_obs

    def get_obs_input_prompt(self, ctrl_type, actor_name, actor_dict,
                             available_actions):
        """
        Generate input prompt for each worker.
        """
        producing = actor_dict['observations'].get('producing', 'NOTHING')
        
        # Extract production progress for cities (CRITICAL for infrastructure tasks)
        production_progress_info = ""
        if ctrl_type == 'city':
            production_progress_info = self._extract_production_progress(actor_dict, producing, available_actions)
        
        # For cities, try to get coordinates from observations if not in actor_dict
        if ctrl_type == 'city' and not actor_dict.get('observations', {}).get('tile'):
            # Try to get city coordinates from self.observations
            city_id = int(actor_name.split()[-1]) if actor_name.split()[-1].isdigit() else None
            if city_id is not None and hasattr(self, 'observations') and 'city' in self.observations:
                orig_city = self.observations['city'].get(city_id, {})
                if 'x' in orig_city and 'y' in orig_city:
                    # Create a temporary tile_info dict for cities
                    actor_dict = actor_dict.copy()
                    if 'observations' not in actor_dict:
                        actor_dict['observations'] = {}
                    if 'tile' not in actor_dict['observations']:
                        actor_dict['observations']['tile'] = {
                            'x': orig_city['x'],
                            'y': orig_city['y']
                        }
        
        zoom_out_obs = self.get_zoom_out_obs(actor_dict)
        zoom_in_obs = self.get_zoom_in_obs(actor_dict)
        actions_for_prompt = list(available_actions)

        if ctrl_type == "city":
            if producing not in [improvement for improvement in IMPR_TYPES
                               ] and producing not in [unit for unit in UNIT_TYPES]:
                producing = "NOTHING"

            actions_for_prompt.append('produce ' + producing)
            # Format actions as indexed list
            indexed_actions = self._format_actions_as_indexed_list(actions_for_prompt)
            prompt = self.strategy_maker.prompt_handler.city_obs_action(
                actor_name=actor_name,
                ctrl_type=ctrl_type,
                zoom_out_obs=zoom_out_obs,
                zoom_in_obs=zoom_in_obs,
                producing=producing,
                production_progress=production_progress_info,  # NEW: Show progress!
                available_actions=indexed_actions,
                general_advise=self.general_advise)
        elif ctrl_type == "unit":
            # Format actions as indexed list
            indexed_actions = self._format_actions_as_indexed_list(actions_for_prompt)
            prompt = self.strategy_maker.prompt_handler.unit_obs_action(
                actor_name=actor_name,
                ctrl_type=ctrl_type,
                zoom_out_obs=zoom_out_obs,
                zoom_in_obs=zoom_in_obs,
                available_actions=indexed_actions,
                general_advise=self.general_advise)
        return prompt

    def generate_general_advise(self):
        """
        Generate general advise for all other workers.
        Now supports long-term planning and short-term advice.
        """
        # Check if we need to generate a new long-term plan
        minitask_info = self.info.get('minitask', {})
        # Get task_type from environment variable (same as get_advisor_input_prompt)
        task_type = os.environ.get('MINITASK_TYPE', '')
        # Also try to get from minitask_info directly (fallback)
        if not task_type and minitask_info:
            task_type = minitask_info.get('type', '')
        
        # NEW: For fullgame, dynamically select advisor skill based on current game phase
        if task_type == 'fullgame' or not task_type:
            # Determine current game phase and select appropriate minitask skill
            selected_skill_type = self._select_advisor_skill_by_phase()
            if selected_skill_type:
                # Load the selected minitask skill for advisor
                task_type = selected_skill_type
                print(f'[Advisor] Selected skill by phase: {selected_skill_type}', flush=True)
        
        # NEW: Load worker skills to blackboard when task starts (independent of long-term plan)
        # Check if task type changed or skills not loaded yet
        task_type_changed = hasattr(self, 'last_task_type') and self.last_task_type != task_type
        skills_not_loaded = not hasattr(self, '_skills_loaded_for_task') or self._skills_loaded_for_task != task_type
        
        if task_type and self.skills_loader and (task_type_changed or skills_not_loaded):
            self._load_worker_skills_to_blackboard(task_type)
            self._skills_loaded_for_task = task_type
        
        # Generate long-term plan if:
        # 1. We have a task and no plan yet, OR
        # 2. Task type changed (new task started)
        # Generate short-term advice (long-term plan generation removed - not needed for current tasks)
        obs_input_prompt = self.get_advisor_input_prompt(
            self.observations, self.info, selected_skill_type=task_type if task_type else None)

        exec_action_name = self.strategy_maker.choose_action(
            obs_input_prompt, ["suggestion"])
        self.general_advise = exec_action_name
        
        # Replace [ID -1] or [ID] placeholders with actual unit IDs
        if self.general_advise:
            self.general_advise = self._replace_id_placeholders(self.general_advise)
        
        if self.general_advise:
            print(f'[Advisor] {self.general_advise[:150]}...', flush=True)
        self.strategy_maker.save_dialogue_to_file(
            os.path.join(
                self.dialogue_dir,
                f"dialogue_T{self.info['turn'] + 1:03d}_advisor_at_{time.strftime('%Y.%m.%d_%H:%M:%S')}.txt"
            ))
        return exec_action_name
    
    def _replace_id_placeholders(self, advise: str) -> str:
        """
        Replace [ID -1] or [ID] placeholders in advisor advice with actual unit IDs.
        
        Examples:
        - "Settler [ID -1]" -> "Settlers 103" (if Settlers 103 exists)
        - "Worker [ID]" -> "Workers 114" (if Workers 114 exists)
        """
        if not advise:
            return advise
        
        import re
        
        # Extract all units and cities from observations
        units = self.observations.get('unit', {})
        cities = self.observations.get('city', {})
        
        # Build mapping: unit_type -> list of (unit_name, unit_id)
        unit_mapping = {}
        for unit_id, unit_obs in units.items():
            unit_type = unit_obs.get('type', '')
            if unit_type:
                unit_name = f"{unit_type} {unit_id}"
                unit_type_lower = unit_type.lower()
                if unit_type_lower not in unit_mapping:
                    unit_mapping[unit_type_lower] = []
                unit_mapping[unit_type_lower].append((unit_name, str(unit_id)))
        
        # Add cities
        for city_id, city_obs in cities.items():
            city_name = f"city {city_id}"
            if 'city' not in unit_mapping:
                unit_mapping['city'] = []
            unit_mapping['city'].append((city_name, str(city_id)))
        
        # Replace placeholders
        result = advise
        
        # First, normalize [ID -1] or [ID] to [ID]
        result = re.sub(r'\[ID\s*-?\s*1?\]', '[ID]', result)
        
        # Also handle patterns like "Workers [-1]" or "Workers [2]" (with numbers)
        # Replace "[-1]" or "[2]" with "[ID]" for processing
        result = re.sub(r'\[(-?\d+)\]', '[ID]', result)
        
        # For each unit type, try to replace with actual IDs
        # CRITICAL: For multiple units of same type, assign different IDs to different occurrences
        for unit_type_lower, unit_list in unit_mapping.items():
            if not unit_list:
                continue
            
            # Try different patterns to match unit type in advice
            patterns_to_try = []
            
            # Exact match (e.g., "settler")
            patterns_to_try.append(unit_type_lower)
            
            # Plural form (e.g., "settlers")
            if unit_type_lower.endswith('s'):
                patterns_to_try.append(unit_type_lower)
                patterns_to_try.append(unit_type_lower[:-1])  # singular
            else:
                patterns_to_try.append(unit_type_lower + 's')  # plural
            
            # Capitalized forms
            for pattern_type in list(patterns_to_try):
                patterns_to_try.append(pattern_type.capitalize())
                patterns_to_try.append(pattern_type.title())
            
            # Try each pattern
            for pattern_type in patterns_to_try:
                # Match: "Settler [ID]", "Workers [ID]", etc. (case-insensitive)
                pattern = rf'\b{re.escape(pattern_type)}\s+\[ID\]'
                matches = list(re.finditer(pattern, result, re.IGNORECASE))
                
                if matches:
                    # For multiple matches of same type, assign different IDs
                    for i, match in enumerate(matches):
                        if i < len(unit_list):
                            unit_name, unit_id = unit_list[i]
                            # Replace this specific occurrence
                            result = result[:match.start()] + f'{pattern_type} {unit_id}' + result[match.end():]
                            # Update match positions for subsequent replacements
                            offset = len(f'{pattern_type} {unit_id}') - len(match.group())
                            # Adjust subsequent match positions
                            for j in range(i + 1, len(matches)):
                                matches[j] = type('Match', (), {
                                    'start': lambda self, m=matches[j]: m.start() + offset,
                                    'end': lambda self, m=matches[j]: m.end() + offset,
                                    'group': matches[j].group
                                })()
        
        return result
    
    def _generate_long_term_plan(self) -> str:
        """
        Generate long-term plan for the current task.
        This is called once at the start of a task.
        
        Returns:
            Long-term plan as a string describing phases
        """
        minitask_info = self.info.get('minitask', {})
        task_type = minitask_info.get('type', '')
        task_description = getattr(self, 'task_type', '')
        
        # Extract global state for planning
        global_state = self._extract_global_state()
        global_state_text = self._format_global_state_for_advisor(global_state)
        
        # Create prompt for long-term planning
        planning_prompt = f"""You are a strategic advisor for FreeCiv. Your task is to create a LONG-TERM PLAN.

**TASK:** {task_description}
**TASK TYPE:** {task_type}

**CURRENT GAME STATE:**
{global_state_text}

**YOUR TASK:**
Break down this task into multiple phases. Each phase should have:
1. A clear objective
2. Prerequisites (what needs to be done before this phase)
3. Success criteria (how to know this phase is complete)

**EXAMPLE:**
For "build infrastructure" task:
- Phase 1: Increase city production
  - Objective: Get cities producing shields per turn
  - Prerequisites: Workers available, improvable tiles nearby
  - Success criteria: At least one city produces >0 shields/turn
- Phase 2: Build infrastructure
  - Objective: Complete buildings (Barracks, Granary, etc.)
  - Prerequisites: Cities producing shields
  - Success criteria: At least one building completed

**OUTPUT:**
Provide a clear, structured long-term plan with phases. Output as plain text (not JSON).

**YOUR LONG-TERM PLAN:**"""

        plan = self.strategy_maker.choose_action(planning_prompt, ["plan"])
        return plan if plan else "No specific plan generated."
    
    def _load_worker_skills_to_blackboard(self, task_type: str):
        """
        Load worker skills for all relevant unit types and store them in blackboard.
        Called once when a minitask starts.
        
        Args:
            task_type: Task type identifier (e.g., 'development_transport')
        """
        if not task_type or not self.skills_loader:
            return
        
        # Common unit types that might be involved in tasks
        # Load skills for each unit type that exists in the skill file
        skill_file = os.path.join(
            self.skills_loader.worker_skills_path, 
            f"{task_type}.txt"
        )
        
        if not os.path.exists(skill_file):
            return
        
        # Read skill file to find all unit types mentioned
        try:
            with open(skill_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Find all unit type sections (## UnitType)
            # Parse the file to find all ## UnitType headers
            import re
            lines = content.split('\n')
            unit_sections = []
            for line in lines:
                line_stripped = line.strip()
                # Match ## UnitType format (e.g., "## Trireme", "## Settlers", "## Workers", "## City")
                if line_stripped.startswith('## ') and not line_stripped.startswith('### '):
                    # Extract unit type name (everything after "## ")
                    unit_type_name = line_stripped[3:].strip()
                    if unit_type_name:  # Make sure it's not empty
                        unit_sections.append(unit_type_name)
            
            # Load skill for each unit type found
            for unit_type in unit_sections:
                skill_content = self.skills_loader.load_worker_skill(task_type, unit_type)
                if skill_content:
                    self.blackboard.worker_skills[unit_type] = skill_content
                    # Also store with lowercase key for case-insensitive matching
                    self.blackboard.worker_skills[unit_type.lower()] = skill_content
                    # Also store singular/plural variants for better matching
                    if unit_type.endswith('s'):
                        # Plural -> also store singular
                        singular = unit_type[:-1]
                        self.blackboard.worker_skills[singular] = skill_content
                        self.blackboard.worker_skills[singular.lower()] = skill_content
                    else:
                        # Singular -> also store plural
                        plural = unit_type + 's'
                        self.blackboard.worker_skills[plural] = skill_content
                        self.blackboard.worker_skills[plural.lower()] = skill_content
            
            # Also load common skills
            common_skill = self.skills_loader._load_common_skills()
            if common_skill:
                # Store common skills separately, will be filtered by unit type when accessed
                self.blackboard.worker_skills['_common'] = common_skill
                
        except Exception as e:
            pass

    def make_single_decision(self, ctrl_type, actor_id, actor_dict):
        """
        Override make_single_decision to pass all context to Worker including task state
        """
        worker = self.workers[(ctrl_type, actor_id)]
        
        # CRITICAL: Update worker.name FIRST, before any operations that might use it
        actor_name = actor_dict.get('name', '')
        if actor_name:
            worker.name = actor_name
            worker.unit_name = actor_name
        else:
            # Fallback: try to construct from ctrl_type and actor_id
            worker.unit_name = f"{ctrl_type} {actor_id}"
            worker.name = worker.unit_name
        
        # Extract and pass task state (NEW - Phase 1)
        minitask_info = self.info.get('minitask', {})
        current_turn = self.info.get('turn', 0)
        if minitask_info:
            task_state = TaskStateExtractor.extract_task_state(minitask_info, current_turn)
            worker.task_state = task_state
            worker.task_state_text = TaskStateExtractor.format_task_state_for_prompt(task_state)
        else:
            worker.task_state = None
            worker.task_state_text = ""
        
        # Set Worker attributes for ToT planning
        worker.general_advise = getattr(self, 'general_advise', 'Explore and develop your civilization.')
        worker.task_description = getattr(self, 'task_type', '')
        # For skills loading, use actual task type identifier (e.g., 'development_transport'), not description
        actual_task_type = minitask_info.get('type', '') if minitask_info else ''
        worker.task_type = actual_task_type if actual_task_type else getattr(self, 'task_type', '')
        worker.skills_loader = self.skills_loader  # Pass skills loader to worker
        worker.reflection_map = self.reflection_map  # Pass reflection to worker
        
        # Pass blackboard reference to worker
        worker.blackboard = self.blackboard
        
        # Get unit_type from actor_dict['name'] (e.g., "Trireme 113" -> "Trireme") and pass to worker
        worker.unit_type_from_obs = None
        if ctrl_type == 'unit':
            # Priority 1: Extract from actor_dict['name'] (LLM wrapper already converts type_rule_name to name like "Trireme 113")
            actor_name = actor_dict.get('name', '')
            if actor_name and ' ' in actor_name:
                # Extract unit type from name (e.g., "Trireme 113" -> "Trireme")
                name_parts = actor_name.split()
                if len(name_parts) >= 2:
                    potential_type = name_parts[0]
                    # Verify it's a valid unit type
                    if potential_type in UNIT_TYPES:
                        worker.unit_type_from_obs = potential_type
            # Priority 2: Try from info['llm_info'] if available
            if not worker.unit_type_from_obs and ctrl_type == 'unit' and actor_id in self.info.get('llm_info', {}).get('unit', {}):
                llm_unit_info = self.info['llm_info']['unit'][actor_id]
                llm_name = llm_unit_info.get('name', '')
                if llm_name and ' ' in llm_name:
                    name_parts = llm_name.split()
                    if len(name_parts) >= 2:
                        potential_type = name_parts[0]
                        if potential_type in UNIT_TYPES:
                            worker.unit_type_from_obs = potential_type
            # Priority 3: Fallback to observations type_rule_name (index) and convert
            if not worker.unit_type_from_obs and actor_id in self.observations.get('unit', {}):
                unit_obs = self.observations['unit'][actor_id]
                # Check if 'type' field exists (already converted by LLM wrapper)
                if 'type' in unit_obs:
                    unit_type = unit_obs.get('type')
                    if unit_type and unit_type != 'Unknown' and unit_type in UNIT_TYPES:
                        worker.unit_type_from_obs = unit_type
                # Otherwise, try type_rule_name (index) and convert
                elif 'type_rule_name' in unit_obs:
                    type_rule_name = unit_obs.get('type_rule_name')
                    if isinstance(type_rule_name, int):
                        try:
                            type_index = int(type_rule_name)
                            if 0 <= type_index < len(UNIT_TYPES):
                                worker.unit_type_from_obs = UNIT_TYPES[type_index]
                        except (ValueError, IndexError, TypeError):
                            worker.unit_type_from_obs = None
                    elif isinstance(type_rule_name, (list, tuple)) and len(type_rule_name) > 0:
                        # Handle one-hot encoding: find index of 1
                        try:
                            type_index = None
                            for i, val in enumerate(type_rule_name):
                                if val == 1 or (isinstance(val, (int, float)) and val > 0.5):
                                    type_index = i
                                    break
                            if type_index is not None and 0 <= type_index < len(UNIT_TYPES):
                                worker.unit_type_from_obs = UNIT_TYPES[type_index]
                        except (ValueError, IndexError, TypeError):
                            worker.unit_type_from_obs = None
        
        # Pass coordination context (NEW)
        worker.coordination_context = self.get_coordination_context(worker, ctrl_type, actor_id)
        
        # StrategicPlanner removed
        worker.strategic_context = ""
        
        # Pass tactical task assignment (NEW - Phase 2)
        # Try multiple name formats to find task assignment
        unit_name_variants = [
            worker.unit_name,  # e.g., "Workers 104"
            f"{ctrl_type} {actor_id}",  # e.g., "unit 104"
            getattr(worker, 'name', worker.unit_name)  # e.g., "Workers 104"
        ]
        
        # CRITICAL: Update unit locations and blackboard from latest observations before getting state summary
        # This ensures position info is up-to-date even within the same turn after actions
        units = self._get_units_info()
        cities = self._get_cities_info()
        self.game_state_provider.update_state(units, cities, self.observations, self.info)
        
        # Also update blackboard with latest positions (for coordination summary)
        self.update_blackboard()
        
        # Get factual game state summary for worker
        worker.tactical_hint = self.game_state_provider.get_state_summary(worker.unit_name)
        
        # Track trajectory for failure collection
        worker.current_actions = []
        worker.current_observations = []
        
        # Get observation prompt for trajectory tracking
        actor_name = actor_dict['name']
        available_actions = actor_dict['available_actions']
        obs_input_prompt = self.get_obs_input_prompt(ctrl_type, actor_name, actor_dict, available_actions)
        
        # Store observation summary for trajectory
        worker.current_observations.append(f"Observation for {actor_name}: {obs_input_prompt[:200]}...")  # Store first 200 chars
        
        # Get state before action for intermediate reward calculation
        state_before = self._get_worker_state(worker, ctrl_type, actor_id)
        
        # Call parent implementation (which will call worker.choose_action and return exec_action_name)
        super().make_single_decision(ctrl_type, actor_id, actor_dict)
        
        # Get state after action for intermediate reward calculation
        state_after = self._get_worker_state(worker, ctrl_type, actor_id)
        
        # After action, let worker declare needs/plans to blackboard
        self.update_worker_blackboard_declarations(worker, ctrl_type, actor_id)
        
        # Calculate intermediate reward (if action was recorded)
        if hasattr(worker, 'current_actions') and worker.current_actions:
            last_action = worker.current_actions[-1]  # Get the most recent action
            
            # Calculate intermediate reward
            intermediate_reward = self.reward_calculator.calculate_reward(
                action=last_action,
                state_before=state_before,
                state_after=state_after,
                score_delta=0,  # We don't track score delta anymore
                task_type=self.task_type
            )
            
            # Log intermediate reward for debugging
            if intermediate_reward != 0:
                from civrealm.freeciv.utils.freeciv_logging import fc_logger
                fc_logger.info(f"Intermediate reward for {actor_name}: {intermediate_reward:.2f} (action: {last_action})")
        
        # Check if task failed and collect trajectory
        if self._should_collect_failed_trajectory() and worker.current_actions:
            self.collect_failed_trajectory(
                worker_name=f"{ctrl_type}_{actor_id}",
                actions=worker.current_actions,
                observations=worker.current_observations,
                failure_reason="Task failed or action execution failed"
            )
    
    def _get_worker_state(self, worker, ctrl_type, actor_id) -> dict:
        """
        Get current state of a worker for intermediate reward calculation.
        
        Returns:
            Dict with production, activity, and other relevant state info
        """
        state = {}
        
        try:
            if ctrl_type == 'city' and actor_id in self.observations.get('city', {}):
                city_obs = self.observations['city'][actor_id]
                
                # Extract production state
                state['production'] = {
                    'current': city_obs.get('producing', 'NOTHING'),
                    'progress': city_obs.get('shield_stock', 0),
                    'cost': city_obs.get('production_cost', 0)
                }
            
            elif ctrl_type == 'unit' and actor_id in self.observations.get('unit', {}):
                unit_obs = self.observations['unit'][actor_id]
                
                # Extract activity state
                state['activity'] = unit_obs.get('activity', 'idle')
                state['activity_progress'] = unit_obs.get('activity_count', 0)
                state['activity_target'] = unit_obs.get('activity_target', 0)
        
        except Exception as e:
            from civrealm.freeciv.utils.freeciv_logging import fc_logger
            fc_logger.warning(f"Failed to extract worker state: {e}")
        
        return state
    
    def update_worker_blackboard_declarations(self, worker, ctrl_type, actor_id):
        """
        Update blackboard with unit state after action.
        Facts only - no prescriptive declarations.
        """
        unit_name = f"{ctrl_type} {actor_id}"
        if hasattr(worker, 'name'):
            unit_name = worker.name
        
        # Record factual state only
        if hasattr(worker, 'current_actions') and worker.current_actions:
            last_action = worker.current_actions[-1] if worker.current_actions else 'unknown'
            self.blackboard.update_unit_state(unit_name, {
                'last_action': last_action,
                'turn': self.info.get('turn', 0)
            })
    
    def get_coordination_context(self, current_worker, current_ctrl_type, current_actor_id):
        """
        Collect coordination context using the shared blackboard.
        This helps units coordinate their actions.
        """
        # Get unit name
        current_unit_name = f"{current_ctrl_type} {current_actor_id}"
        if hasattr(current_worker, 'name'):
            current_unit_name = current_worker.name
        
        # Facts only: no prescriptive hints. Workers should coordinate based on shared state, not be told what to do.
        return self.blackboard.get_coordination_summary(for_unit=current_unit_name)

    def make_decisions(self):
        if self.is_new_turn:
            self.general_advise = self.generate_general_advise()
            
            # Update blackboard turn
            self.blackboard.update_turn(self.turn)
            
            # Update blackboard with current state BEFORE planning
            self.update_blackboard()
            
            # Update game state (facts only, no task assignment)
            from civrealm.freeciv.utils.freeciv_logging import fc_logger
            units = self._get_units_info()
            cities = self._get_cities_info()
            fc_logger.info(f"\n{'='*80}\n📊 UPDATING GAME STATE (Turn {self.turn})\n{'='*80}")
            self.game_state_provider.update_state(units, cities, self.observations, self.info)
            
            # Log game state
            fc_logger.info(f"\nGame state updated: {len(self.game_state_provider.city_resources)} cities tracked")
            
            # Clear old blackboard entries
            self.blackboard.clear_old_entries(max_age=5)
        
        # Ensure general_advise exists
        if not hasattr(self, 'general_advise'):
            self.general_advise = 'Explore and develop your civilization.'

        threads = []
        processed_actors = set()  # Track which actors we're processing this turn
        
        # CRITICAL: Prioritize cities and Settlers (score-generating actions) over other units
        priority_order = ['city', 'unit']  # Process cities first, then units
        other_ctrl_types = [ct for ct in self.info['llm_info'].keys() if ct not in priority_order]
        ordered_ctrl_types = priority_order + other_ctrl_types
        
        for ctrl_type in ordered_ctrl_types:
            if ctrl_type not in self.info['llm_info']:
                continue
                
            # For cities: prioritize by size and production status
            if ctrl_type == 'city':
                city_list = list(self.info['llm_info'][ctrl_type].items())
                # Sort: cities producing buildings first, then cities producing units, then others
                city_list.sort(key=lambda x: (
                    0 if any(b in str(x[1].get('producing', '')).lower() 
                        for b in ['barracks', 'granary', 'library', 'temple', 'marketplace']) 
                    else 1 if any(u in str(x[1].get('producing', '')).lower() 
                        for u in ['settlers', 'warriors']) 
                    else 2,
                    -x[1].get('size', 0)  # Larger cities first
                ))
                
                for actor_id, actor_dict in city_list:
                    if (self.last_taken_actions.get(
                        (ctrl_type, actor_id), ["", -2])[1] == self.turn
                            and ctrl_type != "unit"):
                        print(
                            f"{ctrl_type} {actor_id} tries a second move but rejected."
                        )
                        continue
                    
                    # Check if actor has available actions
                    available_actions = actor_dict.get('available_actions', {})
                    if not available_actions:
                        continue
                    
                    processed_actors.add((ctrl_type, actor_id))
                    thread = threading.Thread(target=self.make_single_decision,
                                              args=(ctrl_type, actor_id,
                                                    actor_dict))
                    threads.append(thread)
                    thread.start()
            
            # For units: prioritize Settlers (can build cities = score), then Workers, then others
            elif ctrl_type == 'unit':
                unit_list = list(self.info['llm_info'][ctrl_type].items())
                # Sort: Settlers first (can build cities = score), then Workers, then others
                unit_list.sort(key=lambda x: (
                    0 if 'settler' in str(x[1].get('name', '')).lower() 
                    else 1 if 'worker' in str(x[1].get('name', '')).lower() 
                    else 2
                ))
                
                for actor_id, actor_dict in unit_list:
                    if (self.last_taken_actions.get(
                        (ctrl_type, actor_id), ["", -2])[1] == self.turn
                            and ctrl_type != "unit"):
                        print(
                            f"{ctrl_type} {actor_id} tries a second move but rejected."
                        )
                        continue
                    
                    # Check if actor has available actions
                    available_actions = actor_dict.get('available_actions', {})
                    if not available_actions:
                        continue
                    
                    processed_actors.add((ctrl_type, actor_id))
                    thread = threading.Thread(target=self.make_single_decision,
                                              args=(ctrl_type, actor_id,
                                                    actor_dict))
                    threads.append(thread)
                    thread.start()
            
            # For other control types: process normally
            else:
                for actor_id, actor_dict in self.info['llm_info'][ctrl_type].items():
                    if (self.last_taken_actions.get(
                        (ctrl_type, actor_id), ["", -2])[1] == self.turn
                            and ctrl_type != "unit"):
                        print(
                            f"{ctrl_type} {actor_id} tries a second move but rejected."
                        )
                        continue
                    
                    # Check if actor has available actions
                    available_actions = actor_dict.get('available_actions', {})
                    if not available_actions:
                        continue
                    
                    processed_actors.add((ctrl_type, actor_id))
                    thread = threading.Thread(target=self.make_single_decision,
                                              args=(ctrl_type, actor_id,
                                                    actor_dict))
                    threads.append(thread)
                    thread.start()
        
        for thread in threads:
            thread.join()
    
    def update_blackboard(self):
        """Update blackboard with current unit states, city production, and resources"""
        # CRITICAL: Update ALL units from observations, not just workers
        # This ensures embarked units (which may not be in self.workers) are also tracked
        all_unit_observations = self.observations.get('unit', {})
        others_unit_observations = self.observations.get('others_unit', {})  # CRITICAL: Enemy units!
        
        # Get my player ID to separate enemies
        my_player_id = 0  # Default to 0
        if self.observations.get('player'):
            my_player_id = 0
        
        # Clear enemy units (will be repopulated)
        self.blackboard.enemy_units = {}
        
        # First, process enemy units from 'others_unit' (CRITICAL for battle tasks!)
        for unit_id, unit_obs in others_unit_observations.items():
            # Get unit name from observations
            unit_type = unit_obs.get('type', 'Unknown')
            unit_name = f"{unit_type} {unit_id}" if unit_type != 'Unknown' else f"unit {unit_id}"
            
            # Get location
            location = 'unknown'
            try:
                if 'x' in unit_obs and 'y' in unit_obs:
                    x = unit_obs['x']
                    y = unit_obs['y']
                    if isinstance(x, (list, np.ndarray)) and len(x) > 0:
                        x = int(x[0])
                    if isinstance(y, (list, np.ndarray)) and len(y) > 0:
                        y = int(y[0])
                    location = (x, y)
            except:
                pass
            
            # Store enemy unit
            self.blackboard.enemy_units[unit_name] = {
                'location': location,
                'unit_type': unit_type,
                'turn': self.turn
            }
        
        # Then, update our units from observations
        for unit_id, unit_obs in all_unit_observations.items():
            # Get unit name - try from worker first, then from observations
            unit_name = None
            worker = None
            for (ctrl_type, actor_id), w in self.workers.items():
                if ctrl_type == 'unit' and actor_id == unit_id:
                    unit_name = f"{ctrl_type} {actor_id}"
                    if hasattr(w, 'name'):
                        unit_name = w.name
                    worker = w
                    break
            
            # If not in workers, construct name from observations
            if unit_name is None:
                unit_type = unit_obs.get('type', 'Unknown')
                unit_name = f"{unit_type} {unit_id}" if unit_type != 'Unknown' else f"unit {unit_id}"
            
            # Get location
            location = 'unknown'
            try:
                if 'x' in unit_obs and 'y' in unit_obs:
                    location = (unit_obs['x'], unit_obs['y'])
            except:
                pass
            
            # Get last action (only for workers)
            last_action = 'unknown'
            if worker and hasattr(worker, 'current_actions') and worker.current_actions:
                last_action = worker.current_actions[-1]
            
            # Determine status
            status = 'unknown'
            if last_action != 'unknown':
                if 'move' in last_action.lower():
                    status = 'moving'
                elif 'build' in last_action.lower() or 'mine' in last_action.lower() or 'irrigate' in last_action.lower():
                    status = 'working'
                elif 'produce' in last_action.lower():
                    status = 'producing'
                else:
                    status = 'idle'
            
            # Get unit type
            unit_type = unit_obs.get('type', 'Unknown')
            
            # Check if this is an enemy unit
            unit_owner = unit_obs.get('owner', 0)
            if isinstance(unit_owner, (list, tuple)) and len(unit_owner) > 0:
                unit_owner = unit_owner[0]
            
            if unit_owner != my_player_id:
                # Enemy unit - store in enemy_units
                self.blackboard.enemy_units[unit_name] = {
                    'location': location,
                    'unit_type': unit_type,
                    'turn': self.turn
                }
            else:
                # Our unit - store in unit_states
                self.blackboard.update_unit_state(unit_name, {
                    'location': location,
                    'last_action': last_action,
                    'status': status,
                    'unit_type': unit_type,  # Record unit type
                    'turn': self.turn
                })
        
        # Also update cities
        for (ctrl_type, actor_id), worker in self.workers.items():
            if ctrl_type == 'city':
                city_name = f"{ctrl_type} {actor_id}"
                if hasattr(worker, 'name'):
                    city_name = worker.name
                
                # Get location
                location = 'unknown'
                try:
                    if actor_id in self.observations.get('city', {}):
                        city_obs = self.observations['city'][actor_id]
                        if 'x' in city_obs and 'y' in city_obs:
                            location = (city_obs['x'], city_obs['y'])
                except:
                    pass
                
                # Get last action
                last_action = 'unknown'
                if hasattr(worker, 'current_actions') and worker.current_actions:
                    last_action = worker.current_actions[-1]
                
                # Determine status
                status = 'unknown'
                if last_action != 'unknown':
                    if 'produce' in last_action.lower():
                        status = 'producing'
                    else:
                        status = 'idle'
                
                self.blackboard.update_unit_state(city_name, {
                    'location': location,
                    'last_action': last_action,
                    'status': status,
                    'unit_type': 'City',
                    'turn': self.turn
                })
        
        # Update city production AND resources (NEW!)
        for city_id, city_info in self.info.get('llm_info', {}).get('city', {}).items():
            city_name = city_info.get('name', f'city {city_id}')
            
            # Get production info
            city_obs = city_info.get('observations', {})
            producing = city_obs.get('producing', 'NOTHING')
            
            # Calculate turns left
            turns_left = None
            shield_stock = city_obs.get('shield_stock', 0)
            prod_output = city_obs.get('prod_output', 0)
            production_cost = city_obs.get('production_cost', 0)
            if prod_output > 0 and production_cost > shield_stock:
                turns_left = (production_cost - shield_stock) // prod_output + 1
            
            self.blackboard.update_city_production(city_name, producing, turns_left)
            
            # NEW: Update city resources (CRITICAL for coordination!)
            food_rate = city_obs.get('food_prod', 0)
            shield_rate = city_obs.get('prod_output', 0)
            trade_rate = city_obs.get('trade_prod', 0)
            
            self.blackboard.update_city_resources(city_name, food_rate, shield_rate, trade_rate)
    
    def _get_current_task_state(self) -> dict:
        """Get current task state for strategic planning"""
        minitask_info = self.info.get('minitask', {})
        if not minitask_info:
            return {
                'description': self.task_type,
                'current_score': 0.0,
                'goal_score': 0.0,
                'turn': self.turn,
                'max_turn': 100,
                'turns_left': 100
            }
        
        return {
            'description': self.task_type,
            'current_score': minitask_info.get('mini_score', 0.0),
            'goal_score': minitask_info.get('mini_goal', 0.0),
            'turn': minitask_info.get('turn', self.turn),
            'max_turn': minitask_info.get('max_turn', 100),
            'turns_left': minitask_info.get('max_turn', 100) - minitask_info.get('turn', self.turn)
        }
    
    def _get_units_info(self) -> dict:
        """Get information about all units for strategic planning"""
        units = {}
        for (ctrl_type, actor_id), worker in self.workers.items():
            if ctrl_type == 'unit':
                # CRITICAL: Use the same format as worker.name!
                unit_name = f"{ctrl_type} {actor_id}"  # e.g., "unit 101"
                
                # Get unit type from observations
                unit_type = 'unknown'
                x, y = 0, 0
                try:
                    if actor_id in self.observations.get('unit', {}):
                        unit_obs = self.observations['unit'][actor_id]
                        unit_type = unit_obs.get('type', 'unknown')
                        x = unit_obs.get('x', 0)
                        y = unit_obs.get('y', 0)
                except:
                    pass
                
                units[unit_name] = {
                    'type': unit_type,
                    'id': actor_id,
                    'x': x,
                    'y': y
                }
        
        return units
    
    def _get_cities_info(self) -> dict:
        """Get information about all cities for strategic planning"""
        cities = {}
        
        # First try from llm_info
        for city_id, city_info in self.info.get('llm_info', {}).get('city', {}).items():
            city_name = city_info.get('name', f'city_{city_id}')
            producing = city_info.get('observations', {}).get('producing', 'NOTHING')
            
            # Get location from observations
            city_obs = city_info.get('observations', {})
            x = city_obs.get('x', None)
            y = city_obs.get('y', None)
            location = (x, y) if x is not None and y is not None else None
            
            cities[city_name] = {
                'id': city_id,
                'producing': producing,
                'location': location
            }
        
        # Also check self.observations for cities that might not have actions
        if hasattr(self, 'observations') and 'city' in self.observations:
            for city_id, city_obs in self.observations['city'].items():
                city_name = f'city {city_id}'
                if city_name not in cities:
                    x = city_obs.get('x', None)
                    y = city_obs.get('y', None)
                    location = (x, y) if x is not None and y is not None else None
                    producing = city_obs.get('producing', 'NOTHING')
                    
                    cities[city_name] = {
                        'id': city_id,
                        'producing': producing,
                        'location': location
                    }
        
        return cities

    def handle_conflict_actions(self, action):
        """
        Handle conflict actions by adding it into list
        self.conflict_action_list.
        """
        self.conflict_action_list += [action]

    def regenerate_conflict_actions(self, observations, info):
        """Follow a similar logic of make_decisions."""

        print("Regenerating_conflict_actions")
        print(self.chosen_actions.qsize(), self.current_deconflict_depth)
        self.handle_new_turn(observations, info)
    
    def collect_failed_trajectory(self, worker_name, actions, observations, failure_reason):
        """
        Collect failed trajectory for self-reflection learning.
        
        Args:
            worker_name: Name of the worker (e.g., "unit_101")
            actions: List of actions taken
            observations: List of observations received
            failure_reason: Reason for failure
        """
        if not actions:  # Skip if no actions were taken
            return
            
        trajectory = {
            'worker': worker_name,
            'actions': actions.copy() if isinstance(actions, list) else [actions],
            'observations': observations.copy() if isinstance(observations, list) else [observations],
            'task_type': getattr(self, 'task_type', 'unknown'),
            'failure_reason': failure_reason,
            'turn': self.info.get('turn', 0) if hasattr(self, 'info') else 0
        }
        self.failed_trajectories.append(trajectory)
        
        # Generate reflection if we have enough failed trajectories
        if len(self.failed_trajectories) > len(self.reflection_map):
            self.generate_reflection()
    
    def generate_reflection(self):
        """
        Generate self-reflection from trajectories using LLM.
        Can analyze both failed and successful trajectories.
        """
        if len(self.failed_trajectories) == 0:
            return
        
        # Select recent trajectories
        recent_trajectories = self.failed_trajectories[-self.max_reflection_trajectories:]
        
        # Check if any trajectory indicates failure
        has_failures = any(traj.get('failure_reason', '').lower() in ['task failed', 'action execution failed'] 
                          for traj in recent_trajectories)
        
        # Format trajectories for reflection prompt
        trajectories_text = self._format_trajectories_for_reflection(recent_trajectories)
        
        # Build reflection prompt based on whether we have failures
        if has_failures:
            reflection_prompt = f"""Analyze the following failed trajectories and provide insights:

{trajectories_text}

Please provide:
1. Analysis of failure reasons
2. How to avoid similar errors
3. Better strategy suggestions

Keep your response concise, within 200 words.
"""
        else:
            # For successful trajectories, analyze what worked well
            reflection_prompt = f"""Analyze the following trajectories and provide insights:

{trajectories_text}

Please provide:
1. What strategies worked well
2. What could be improved
3. Better strategy suggestions for future tasks

Keep your response concise, within 200 words.
"""
        
        # Generate reflection using Advisor's LLM
        try:
            from civrealm.freeciv.utils.freeciv_logging import fc_logger
            reflection = self.strategy_maker.generate_reflection(reflection_prompt)
            self.reflection_map.append({
                'reflection': reflection,
                'based_on_trajectories': len(recent_trajectories),
                'turn': self.info.get('turn', 0) if hasattr(self, 'info') else 0
            })
            
            # Keep only the latest reflection
            if len(self.reflection_map) > 1:
                self.reflection_map = self.reflection_map[-1:]
            
            fc_logger.info(f'Generated reflection based on {len(recent_trajectories)} trajectories')
        except Exception as e:
            from civrealm.freeciv.utils.freeciv_logging import fc_logger
            fc_logger.warning(f'Failed to generate reflection: {e}')
    
    def _format_trajectories_for_reflection(self, trajectories):
        """
        Format trajectories for reflection prompt.
        
        Args:
            trajectories: List of trajectory dictionaries
            
        Returns:
            Formatted string for prompt
        """
        formatted = []
        for i, traj in enumerate(trajectories, 1):
            actions_str = ', '.join(traj['actions']) if isinstance(traj['actions'], list) else str(traj['actions'])
            formatted.append(f"""
Failed Trajectory {i}:
- Worker: {traj['worker']}
- Task Type: {traj['task_type']}
- Turn: {traj['turn']}
- Actions: {actions_str}
- Failure Reason: {traj['failure_reason']}
""")
        return '\n'.join(formatted)
    
    def _should_collect_failed_trajectory(self):
        """
        Determine if we should collect a failed trajectory.
        
        Returns:
            True if task failed or certain conditions are met
        """
        if not hasattr(self, 'info'):
            return False
        
        # Check if minitask failed
        minitask_info = self.info.get('minitask', {})
        if minitask_info:
            is_success = minitask_info.get('is_mini_success', -1)
            # Collect trajectory if explicitly failed (is_mini_success == 0)
            if is_success == 0:
                return True
            # Also collect if task ended but success status is unknown
            # (might indicate failure due to timeout or other issues)
            status = minitask_info.get('status', 0)
            if status == 1 and is_success == -1:  # Game ended but success unknown
                return True
        
        return False
    
    def collect_all_trajectories_on_task_end(self, info):
        """
        Collect trajectories from all workers when task ends (success or failure).
        This is called externally (e.g., from run_minitask.py) when task completes.
        
        Args:
            info: Info dict containing minitask information
        """
        minitask_info = info.get('minitask', {})
        is_success = minitask_info.get('is_mini_success', -1)
        
        # Collect trajectories from all workers
        for (ctrl_type, actor_id), worker in self.workers.items():
            if hasattr(worker, 'current_actions') and worker.current_actions:
                failure_reason = "Task completed" if is_success == 1 else "Task failed"
                self.collect_failed_trajectory(
                    worker_name=f"{ctrl_type}_{actor_id}",
                    actions=worker.current_actions,
                    observations=getattr(worker, 'current_observations', []),
                    failure_reason=failure_reason
                )
        
        # Generate reflection if enabled (even on success for testing)
        if self.enable_reflection_on_success or is_success != 1:
            if len(self.failed_trajectories) > len(self.reflection_map):
                self.generate_reflection()

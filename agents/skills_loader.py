"""
Skills Library Loader
Loads advisor and worker skills from prompt_collections/civ_prompts/
"""
import os
from typing import Optional, Dict

from civrealm.freeciv.utils.freeciv_logging import fc_logger


class SkillsLoader:
    """Load and cache skills for advisors and workers"""
    
    def __init__(self, base_path: Optional[str] = None):
        """
        Initialize SkillsLoader
        
        Args:
            base_path: Base path to prompt_collections/civ_prompts/
                      If None, auto-detect from current file location
        """
        if base_path is None:
            # Auto-detect: assume we're in agents/ directory
            current_dir = os.path.dirname(os.path.abspath(__file__))
            base_path = os.path.join(
                os.path.dirname(current_dir),
                'prompt_collections', 'civ_prompts'
            )
        self.base_path = base_path
        self.advisor_skills_path = os.path.join(base_path, 'advisor_skills')
        self.worker_skills_path = os.path.join(base_path, 'worker_skills')
        
        # Cache for loaded skills
        self._advisor_skills_cache: Dict[str, str] = {}
        self._worker_skills_cache: Dict[str, str] = {}  # task_type -> full content
        self._worker_skills_by_unit_cache: Dict[str, Dict[str, str]] = {}  # task_type -> {unit_type: content}
        self._common_skills_cache: Optional[str] = None  # Common skills (loaded once)
    
    def load_advisor_skill(self, task_type: str) -> Optional[str]:
        """
        Load advisor skill for given task type
        
        Args:
            task_type: Task type (e.g., 'development_transport')
            
        Returns:
            Skill content as string, or None if not found
        """
        if task_type in self._advisor_skills_cache:
            return self._advisor_skills_cache[task_type]
        
        skill_file = os.path.join(self.advisor_skills_path, f"{task_type}.txt")
        if not os.path.exists(skill_file):
            fc_logger.warning(f"[Skills] Advisor skill not found: {skill_file}")
            return None
        
        try:
            with open(skill_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            self._advisor_skills_cache[task_type] = content
            fc_logger.info(f"[Skills] Loaded advisor skill: {task_type}")
            return content
        except Exception as e:
            fc_logger.error(f"[Skills] Failed to load advisor skill {task_type}: {e}")
            return None
    
    def _load_common_skills(self) -> str:
        """
        Load common skills that apply to all workers
        
        Returns:
            Common skills content as string, or empty string if not found
        """
        if self._common_skills_cache is not None:
            return self._common_skills_cache
        
        common_file = os.path.join(self.worker_skills_path, '_common.txt')
        if not os.path.exists(common_file):
            self._common_skills_cache = ""
            return ""
        
        try:
            with open(common_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            self._common_skills_cache = content
            fc_logger.info(f"[Skills] Loaded common worker skills")
            return content
        except Exception as e:
            fc_logger.warning(f"[Skills] Failed to load common skills: {e}")
            self._common_skills_cache = ""
            return ""
    
    def load_worker_skill(self, task_type: str, unit_type: Optional[str] = None) -> Optional[str]:
        """
        Load worker skill for given task type and optionally filter by unit type
        Automatically includes common skills at the beginning
        
        Args:
            task_type: Task type (e.g., 'development_transport')
            unit_type: Optional unit type (e.g., 'Trireme', 'Settlers', 'city')
                      If provided, extracts only the section for that unit type
                      If None, returns full skill content
            
        Returns:
            Skill content as string (filtered by unit_type if provided, with common skills prepended), or None if not found
        """
        # If unit_type is provided, try to get from cache first
        if unit_type:
            if task_type in self._worker_skills_by_unit_cache:
                unit_cache = self._worker_skills_by_unit_cache[task_type]
                if unit_type in unit_cache:
                    return unit_cache[unit_type]
        
        # Load full content (from cache or file)
        if task_type not in self._worker_skills_cache:
            skill_file = os.path.join(self.worker_skills_path, f"{task_type}.txt")
            if not os.path.exists(skill_file):
                fc_logger.warning(f"[Skills] Worker skill not found: {skill_file}")
                return None
            
            try:
                with open(skill_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                self._worker_skills_cache[task_type] = content
                fc_logger.info(f"[Skills] Loaded worker skill: {task_type}")
            except Exception as e:
                fc_logger.error(f"[Skills] Failed to load worker skill {task_type}: {e}")
                return None
        
        full_content = self._worker_skills_cache[task_type]
        
        # If unit_type is provided, extract the section for that unit type
        if unit_type:
            # Parse content to extract section for unit_type
            # Format: ## UnitType\n...content...
            lines = full_content.split('\n')
            current_unit = None
            current_section = []
            sections = {}
            
            for line in lines:
                line_stripped = line.strip()
                # Check if this is a section header (## UnitType)
                if line_stripped.startswith('## '):
                    # Save previous section
                    if current_unit and current_section:
                        sections[current_unit] = '\n'.join(current_section).strip()
                    # Start new section
                    current_unit = line_stripped[3:].strip()
                    current_section = []
                elif current_unit:
                    current_section.append(line)
            
            # Save last section
            if current_unit and current_section:
                sections[current_unit] = '\n'.join(current_section).strip()
            
            # Initialize cache if needed
            if task_type not in self._worker_skills_by_unit_cache:
                self._worker_skills_by_unit_cache[task_type] = {}
            
            # Try to find matching unit type (case-insensitive, handle singular/plural)
            unit_type_lower = unit_type.lower()
            # Handle singular/plural matching (e.g., "Settler" matches "Settlers")
            unit_type_variants = [unit_type_lower]
            if unit_type_lower.endswith('s'):
                unit_type_variants.append(unit_type_lower[:-1])  # Remove 's' for singular
            else:
                unit_type_variants.append(unit_type_lower + 's')  # Add 's' for plural
            
            for cached_unit, content in sections.items():
                cached_unit_lower = cached_unit.lower()
                # Check exact match or variant match
                if cached_unit_lower == unit_type_lower or cached_unit_lower in unit_type_variants or unit_type_lower in [cached_unit_lower[:-1] if cached_unit_lower.endswith('s') else cached_unit_lower + 's']:
                    # Prepend common skills
                    common_skills = self._load_common_skills()
                    if common_skills:
                        # Filter common skills based on unit type
                        # Production rules for cities, path planning for units
                        filtered_common = self._filter_common_skills(common_skills, unit_type)
                        if filtered_common:
                            result = filtered_common + "\n\n" + content
                            self._worker_skills_by_unit_cache[task_type][unit_type] = result
                            fc_logger.info(f"[Skills] Extracted worker skill for {task_type}/{unit_type}")
                            return result
                    # Cache and return without common skills if filtering returns empty
                    self._worker_skills_by_unit_cache[task_type][unit_type] = content
                    fc_logger.info(f"[Skills] Extracted worker skill for {task_type}/{unit_type}")
                    return content
            
            # If not found, return full content as fallback (some skills may not have unit-specific sections)
            fc_logger.warning(f"[Skills] Unit type '{unit_type}' not found in worker skill {task_type}, returning full content")
            # Prepend common skills
            common_skills = self._load_common_skills()
            if common_skills:
                filtered_common = self._filter_common_skills(common_skills, unit_type)
                if filtered_common:
                    return filtered_common + "\n\n" + full_content
            return full_content
        
        # Return full content if no unit_type specified
        # Prepend common skills (no filtering needed when unit_type is None)
        common_skills = self._load_common_skills()
        if common_skills:
            return common_skills + "\n\n" + full_content
        return full_content
    
    def _filter_common_skills(self, common_skills: str, unit_type: Optional[str] = None) -> str:
        """
        Filter common skills based on unit type
        
        Args:
            common_skills: Full common skills content
            unit_type: Unit type (e.g., 'city', 'Trireme', 'Settlers')
            
        Returns:
            Filtered common skills (only relevant sections)
        """
        if not unit_type:
            return common_skills
        
        unit_type_lower = unit_type.lower()
        lines = common_skills.split('\n')
        result = []
        in_relevant_section = False
        in_role_constraint = False
        current_role = None
        
        for line in lines:
            line_stripped = line.strip()
            
            # Keep main section header (## Common Rules)
            if line_stripped.startswith('## ') and not line_stripped.startswith('### '):
                result.append(line)
                continue
            
            # Check if this is Role Constraints section
            if line_stripped.startswith('### Role Constraints'):
                in_role_constraint = True
                result.append(line)
                continue
            
            # Check if this is a role subsection (#### City, #### Trireme, etc.)
            if line_stripped.startswith('#### '):
                role_name = line_stripped[5:].strip()
                role_name_lower = role_name.lower()
                # Handle singular/plural matching
                if role_name_lower == unit_type_lower or \
                   (role_name_lower.endswith('s') and role_name_lower[:-1] == unit_type_lower) or \
                   (unit_type_lower.endswith('s') and unit_type_lower[:-1] == role_name_lower) or \
                   (unit_type_lower == 'settler' and role_name_lower == 'settlers') or \
                   (unit_type_lower == 'settlers' and role_name_lower == 'settler'):
                    current_role = role_name
                    in_relevant_section = True
                    result.append(line)
                else:
                    current_role = None
                    in_relevant_section = False
            # Check if this is a subsection header (###)
            elif line_stripped.startswith('### '):
                section_name = line_stripped[4:].strip()
                in_role_constraint = False
                # Production Rules for cities
                if 'Production' in section_name and unit_type_lower == 'city':
                    in_relevant_section = True
                    result.append(line)
                # Path Planning for units (not cities)
                elif 'Path Planning' in section_name and unit_type_lower != 'city':
                    in_relevant_section = True
                    result.append(line)
                else:
                    in_relevant_section = False
            elif in_relevant_section or (in_role_constraint and current_role):
                # Include content of relevant section
                result.append(line)
        
        return '\n'.join(result).strip()
    
    def get_skill_index(self) -> Dict[str, list]:
        """
        Get index of available skills
        
        Returns:
            Dict with 'advisor' and 'worker' keys, each containing list of available task types
        """
        advisor_skills = []
        worker_skills = []
        
        if os.path.exists(self.advisor_skills_path):
            for f in os.listdir(self.advisor_skills_path):
                if f.endswith('.txt'):
                    advisor_skills.append(f[:-4])  # Remove .txt extension
        
        if os.path.exists(self.worker_skills_path):
            for f in os.listdir(self.worker_skills_path):
                if f.endswith('.txt') and not f.startswith('_'):  # Skip common skills file
                    worker_skills.append(f[:-4])  # Remove .txt extension
        
        return {
            'advisor': sorted(advisor_skills),
            'worker': sorted(worker_skills)
        }
    
    def get_worker_skill_summary(self, task_type: str, unit_type: Optional[str] = None) -> Optional[str]:
        """
        Get summary of worker skill for given task type and unit type
        Extracts the key information (When advice is... or Correct Flow) for skill index
        
        Args:
            task_type: Task type (e.g., 'development_transport')
            unit_type: Optional unit type (e.g., 'Trireme', 'Settlers', 'city')
                      If provided, extracts only the section for that unit type
                      If None, extracts from first unit section found
        
        Returns:
            Skill summary as string (first few lines of the relevant section), or None if not found
        """
        # Load full content
        if task_type not in self._worker_skills_cache:
            skill_file = os.path.join(self.worker_skills_path, f"{task_type}.txt")
            if not os.path.exists(skill_file):
                return None
            
            try:
                with open(skill_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                self._worker_skills_cache[task_type] = content
            except Exception as e:
                fc_logger.error(f"[Skills] Failed to load worker skill {task_type}: {e}")
                return None
        
        full_content = self._worker_skills_cache[task_type]
        
        # If unit_type is provided, extract the section for that unit type
        if unit_type:
            lines = full_content.split('\n')
            current_unit = None
            current_section = []
            target_unit_lower = unit_type.lower()
            
            for line in lines:
                line_stripped = line.strip()
                # Check if this is a section header (## UnitType)
                if line_stripped.startswith('## '):
                    # Check if previous section matches
                    if current_unit:
                        unit_lower = current_unit.lower()
                        # Handle singular/plural matching
                        if (unit_lower == target_unit_lower or 
                            (unit_lower.endswith('s') and unit_lower[:-1] == target_unit_lower) or
                            (target_unit_lower.endswith('s') and target_unit_lower[:-1] == unit_lower) or
                            (target_unit_lower == 'settler' and unit_lower == 'settlers') or
                            (target_unit_lower == 'settlers' and unit_lower == 'settler')):
                            # Extract summary (first few lines with key info)
                            summary_lines = []
                            for sec_line in current_section[:5]:  # First 5 lines
                                sec_line_stripped = sec_line.strip()
                                if sec_line_stripped and not sec_line_stripped.startswith('#'):
                                    summary_lines.append(sec_line_stripped)
                                    if len(summary_lines) >= 3:  # Get first 3 non-empty lines
                                        break
                            if summary_lines:
                                return '\n'.join(summary_lines)
                    # Start new section
                    current_unit = line_stripped[3:].strip()
                    current_section = []
                elif current_unit:
                    current_section.append(line)
            
            # Check last section
            if current_unit:
                unit_lower = current_unit.lower()
                if (unit_lower == target_unit_lower or 
                    (unit_lower.endswith('s') and unit_lower[:-1] == target_unit_lower) or
                    (target_unit_lower.endswith('s') and target_unit_lower[:-1] == unit_lower) or
                    (target_unit_lower == 'settler' and unit_lower == 'settlers') or
                    (target_unit_lower == 'settlers' and unit_lower == 'settler')):
                    summary_lines = []
                    for sec_line in current_section[:5]:
                        sec_line_stripped = sec_line.strip()
                        if sec_line_stripped and not sec_line_stripped.startswith('#'):
                            summary_lines.append(sec_line_stripped)
                            if len(summary_lines) >= 3:
                                break
                    if summary_lines:
                        return '\n'.join(summary_lines)
        
        # If no unit_type or not found, extract from first section
        lines = full_content.split('\n')
        current_section = []
        in_section = False
        
        for line in lines:
            line_stripped = line.strip()
            if line_stripped.startswith('## ') and not line_stripped.startswith('### '):
                if in_section and current_section:
                    # Extract summary from first section
                    summary_lines = []
                    for sec_line in current_section[:5]:
                        sec_line_stripped = sec_line.strip()
                        if sec_line_stripped and not sec_line_stripped.startswith('#'):
                            summary_lines.append(sec_line_stripped)
                            if len(summary_lines) >= 3:
                                break
                    if summary_lines:
                        return '\n'.join(summary_lines)
                in_section = True
                current_section = []
            elif in_section:
                current_section.append(line)
        
        # Check last section
        if current_section:
            summary_lines = []
            for sec_line in current_section[:5]:
                sec_line_stripped = sec_line.strip()
                if sec_line_stripped and not sec_line_stripped.startswith('#'):
                    summary_lines.append(sec_line_stripped)
                    if len(summary_lines) >= 3:
                        break
            if summary_lines:
                return '\n'.join(summary_lines)
        
        return None


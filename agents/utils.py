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


def print_current(message):
    """打印当前处理的单位/城市信息"""
    print(f'\033[4m\033[45m {message} \033[0m')


def print_action(message, action):
    """打印选择的动作信息"""
    print(f'\033[31m\033[42m {message} {action} \033[0m')


def print_step(message):
    """打印步骤信息"""
    print(f'\033[1m\033[46m {message} \033[0m')

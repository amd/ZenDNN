# *******************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/
#
# The CPUs a team takes, for the pod jobs of the tuner (backends/common.py embeds this
# file in them) and replay/run_replay.sh, which sources it.
#
# place_cpus LIST TEAM prints LIST's CPUs (comma separated) in the order a team takes
# them: a CPU of every core of LIST first (its lowest sibling in LIST), the L3 domains
# holding the most cores of LIST first (then by domain) and each domain's cores in order,
# then the cores' further SMT siblings in LIST in the same order; then "cpus=N cores=C
# team_cores=X team_domains=Y" of the first TEAM of them; then a warning where TEAM is
# more than LIST's CPUs or cores.  The topology is sysfs's under SYS_CPU (default
# /sys/devices/system/cpu); where a CPU of LIST has none (its siblings or its L3's CPUs
# unreadable), LIST stays in its own order and cores, team_cores and team_domains are 0.
place_cpus() {
    local sys=${SYS_CPU:-/sys/devices/system/cpu} c l3 n rows=""
    for c in ${1//,/ }; do
        l3=$(grep -lx 3 "$sys/cpu$c"/cache/index*/level 2>/dev/null | head -n 1)
        if [ ! -r "$sys/cpu$c/topology/thread_siblings_list" ] || [ -z "$l3" ] \
            || [ ! -r "${l3%level}shared_cpu_list" ]; then
            rows=""
            break
        fi
        rows+="$c $(cat "$sys/cpu$c/topology/thread_siblings_list") $(cat "${l3%level}shared_cpu_list")"$'\n'
    done
    if [ -z "$rows" ]; then
        n=$(echo "$1" | tr ',' '\n' | grep -c .)
        echo "$1"
        echo "cpus=$n cores=0 team_cores=0 team_domains=0"
        if [ "$2" -gt "$n" ]; then echo "warning: a team of $2 threads on $n CPUs: threads share CPUs"; fi
        return 0
    fi
    # Per CPU: its rank among its core's siblings in LIST, its domain's cores of LIST (negated, most
    # first), its domain and core (the first CPU of each one's list).
    printf '%s' "$rows" | awk '
        function first(l,   a) { split(l, a, /[,-]/); return a[1] + 0 }
        { cpu[NR] = $1 + 0; core[NR] = first($2); dom[NR] = first($3)
          if (!((dom[NR], core[NR]) in seen)) { seen[dom[NR], core[NR]] = 1; cores[dom[NR]]++ } }
        END { for (i = 1; i <= NR; i++) {
                  sib = 0
                  for (j = 1; j <= NR; j++) if (core[j] == core[i] && cpu[j] < cpu[i]) sib++
                  print sib, -cores[dom[i]], dom[i], core[i], cpu[i] } }' |
        sort -k1,1n -k2,2n -k3,3n -k4,4n |
        awk -v team="$2" '
            { list = list (NR > 1 ? "," : "") $5; all[$4] = 1; if (NR <= team) { mine[$4] = 1; doms[$3] = 1 } }
            END { for (k in all) nc++; for (k in mine) tc++; for (k in doms) td++
                  print list
                  printf "cpus=%d cores=%d team_cores=%d team_domains=%d\n", NR, nc, tc, td
                  if (team > NR) printf "warning: a team of %d threads on %d CPUs: threads share CPUs\n", team, NR
                  else if (team > nc) printf "warning: a team of %d threads on %d cores: SMT siblings share cores\n", team, nc }'
}

# cpuset_cpus prints the CPUs of this process's cpuset (Cpus_allowed_list), comma separated.
cpuset_cpus() {
    awk '/Cpus_allowed_list/{print $2}' /proc/self/status | tr ',' '\n' |
        awk -F- '{ if (NF == 2) for (i = $1; i <= $2; i++) printf "%d\n", i; else printf "%d\n", $1 }' | paste -sd, -
}

# place_team TEAM keeps in LIST the CPUs a team of TEAM threads takes of LIST (the first TEAM of place_cpus's
# order) and prints "placement: threads=TEAM cpus=..." and its warnings.  It sets LIST: call it in this shell.
place_team() {
    local place
    place=$(place_cpus "$LIST" "$1")
    LIST=$(echo "$place" | head -n 1 | tr ',' '\n' | head -n "$1" | paste -sd, -)
    echo "$place" | tail -n +2 | sed "1s/^/placement: threads=$1 /"
}

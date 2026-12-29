import type { ReactNode } from "react"

import { PageHeader } from "@/components/common/PageHeader"
import { ResultsGate } from "@/components/common/ResultsGate"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableRow } from "@/components/ui/table"
import type { Results } from "@/lib/types"

function Section({ title, description, children }: { title: string; description?: string; children: ReactNode }) {
  return (
    <Card className="gap-3">
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        {description && <CardDescription>{description}</CardDescription>}
      </CardHeader>
      <CardContent className="space-y-3 text-sm leading-relaxed text-muted-foreground">{children}</CardContent>
    </Card>
  )
}

function Code({ children }: { children: ReactNode }) {
  return (
    <pre className="overflow-x-auto rounded-lg border bg-background/60 p-3 font-mono text-xs leading-relaxed text-foreground">
      {children}
    </pre>
  )
}

function KeyValueTable({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <Table>
      <TableBody>
        {rows.map(([key, value]) => (
          <TableRow key={key}>
            <TableCell className="w-48 font-medium text-foreground">{key}</TableCell>
            <TableCell className="text-wrap whitespace-normal">{value}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

function Content({ results }: { results: Results }) {
  const { config, training } = results
  const { reward } = config
  const agent = training.agent

  return (
    <div className="space-y-6">
      <PageHeader
        title="Method"
        description="How the problem is framed as reinforcement learning, what the simulator assumes, how the agent learns, and how it is evaluated."
      />

      <Section
        title="The problem"
        description="Balancing performance against cost under changing traffic"
      >
        <p>
          A cloud application sees traffic that rises, spikes and falls. Too few instances cause long queues, slow
          responses and dropped requests; too many waste money. Scaling decisions also have delayed consequences, which
          makes this a <em>sequential decision problem</em> rather than a one-shot prediction.
        </p>
        <p>
          That is why reinforcement learning fits: the agent is not given the right action for each situation. It
          tries actions, receives a reward signal, and learns a policy that maximises long-run reward.
        </p>
      </Section>

      <Section title="MDP formulation" description="States, actions, transitions, rewards and discounting">
        <KeyValueTable
          rows={[
            [
              "Agent",
              "The autoscaling controller (a Q-table with an ε-greedy policy while learning).",
            ],
            ["Environment", "A Gymnasium simulator of a horizontally scaled application."],
            [
              "State",
              `(CPU level, traffic level, queue level, instances). Discretised into ${config.cpu_bins.length + 1} × ${config.demand_bins.length + 1} × ${config.queue_bins.length + 1} × ${config.max_instances - config.min_instances + 1} states so a Q-table can hold them.`,
            ],
            [
              "Actions",
              `Scale down (−1), maintain, scale up (+1), clipped to ${config.min_instances}–${config.max_instances} instances.`,
            ],
            [
              "Transition",
              "Instance count changes immediately; arriving requests join the queue and instances process what their capacity allows. Traffic comes from a seeded stochastic workload generator.",
            ],
            ["Episode", `${config.episode_length} steps of one workload. Treated as a truncated (continuing) task, so the learner still bootstraps from the final state.`],
            ["Discount γ", `${agent.gamma}: future consequences of a scaling decision matter.`],
          ]}
        />
      </Section>

      <Section
        title="Reward function"
        description="Every step is a weighted penalty, so the agent maximises the negative of what it wants to avoid"
      >
        <Code>{`reward = -( ${reward.latency} · latency_penalty
          + ${reward.dropped} · dropped_ratio
          + ${reward.cost} · active_instances / ${config.max_instances}
          + ${reward.scaling} · instance_count_changed )

latency_penalty = min(${reward.max_latency_penalty}, max(0, (latency − ${config.sla_latency_ms} ms) / ${config.sla_latency_ms} ms))`}</Code>
        <p>
          The scaling term discourages flapping. The weights are design choices: the churn weight was raised from 0.1
          to {reward.scaling} after the agent changed the fleet size far too often. Poorly balanced weights teach the
          wrong behaviour, for example a cost penalty that is too large makes the agent under-provision.
        </p>
      </Section>

      <Section title="Learning algorithm" description="Tabular Q-learning, implemented from scratch">
        <Code>{`Q(s, a) ← Q(s, a) + α · ( r + γ · max_a' Q(s', a') − Q(s, a) )

α = ${agent.alpha}    γ = ${agent.gamma}
ε: ${agent.epsilon_start} → ${agent.epsilon_min}, multiplied by ${agent.epsilon_decay} each episode`}</Code>
        <ul className="list-disc space-y-1.5 pl-5">
          <li>
            <strong className="text-foreground">Why Q-learning:</strong> three discrete actions and a small discretised
            state space make a Q-table sufficient, transparent and easy to explain. It is off-policy: it learns the
            greedy policy while still exploring.
          </li>
          <li>
            <strong className="text-foreground">Exploration:</strong> ε-greedy with decay. Training episodes also start
            from a random instance count, a random traffic scale (0.5–1.5× the scenario) and, in a quarter of episodes, a
            starting backlog, so the agent is not tuned to one demand level.
          </li>
          <li>
            <strong className="text-foreground">Never-visited states</strong> default to &quot;maintain&quot; at decision
            time, a safe fallback.
          </li>
          <li>
            <strong className="text-foreground">Beyond this project:</strong> DQN, SARSA and Monte Carlo variants are
            natural extensions, but are not needed for this problem size.
          </li>
        </ul>
      </Section>

      <Section title="Simulator assumptions" description="All values are configurable simulation parameters, not measurements of a real cloud">
        <KeyValueTable
          rows={[
            ["Capacity", `${config.capacity_per_instance} requests per instance per step`],
            ["Queue capacity", `${config.queue_capacity} requests; anything beyond is dropped`],
            ["Latency", `${config.base_latency_ms} ms ÷ (1 − CPU) plus ${config.backlog_delay_ms} ms per step-worth of backlog`],
            ["SLA target", `${config.sla_latency_ms} ms (a step also violates the SLA if requests are dropped)`],
            ["Cost", `${config.instance_cost_per_step} per instance per step`],
            ["Traffic", "Six synthetic scenarios (stable, spike, ramp up, ramp down, periodic, random walk) with random parameters per seed."],
          ]}
        />
      </Section>

      <Section title="Baselines and evaluation">
        <ul className="list-disc space-y-1.5 pl-5">
          <li>
            <strong className="text-foreground">Fixed (4 and 8 instances):</strong> static provisioning at a mid size
            and at peak size.
          </li>
          <li>
            <strong className="text-foreground">Threshold autoscaler:</strong> +1 instance above 70% CPU, −1 below 30%,
            with a 3-step cooldown, similar to common cloud rules.
          </li>
          <li>
            <strong className="text-foreground">Fair comparison:</strong> every controller sees identical workloads, and
            evaluation seeds are disjoint from training seeds, so results are on unseen workloads.
          </li>
        </ul>
      </Section>

      <Section title="Limitations">
        <ul className="list-disc space-y-1.5 pl-5">
          <li>It is a simulation: no instance start-up delay, cold caches, multi-tier services or real traffic.</li>
          <li>
            The agent observes queue and traffic level, while the threshold baseline sees only CPU, so part of the
            difference reflects information, not just learning.
          </li>
          <li>Reward weights and bin edges were tuned lightly; other choices would shift the trade-offs.</li>
          <li>The learned policy changes the fleet size more often than the rule-based baseline.</li>
        </ul>
      </Section>
    </div>
  )
}

export default function Method() {
  return <ResultsGate>{(results) => <Content results={results} />}</ResultsGate>
}

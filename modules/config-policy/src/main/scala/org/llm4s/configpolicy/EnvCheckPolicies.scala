package org.llm4s.configpolicy

import org.llm4s.config.OpenAICompatibleConfigKeys
import org.llm4s.llmconnect.config.OpenAICompatibleConfig

import java.util.Locale

/**
 * Environment-variable-based config-policy CLI.
 *
 * Alternative facet to the catalog/HOCON [[CheckPolicies]] entry point.
 * Reads `LLM_*` environment variables, evaluates them against a named preset
 * ([[DefaultPolicies]]) and reports Pass/Warn/Skip/Fail.
 *
 * Usage: `--env=<name> --preset=<preset> [--verbose]`.
 *
 * Exit codes: `0` when every evaluated policy passes, `1` when any policy fails, and `2` when the
 * preset is unknown or every policy in it is skipped for the chosen env, so nothing was checked.
 *
 * `LLM_MAX_TOKENS` and `LLM_REASONING_BUDGET`, when set and not blank, must be whole numbers from
 * `0` to `Int.MaxValue`. An unreadable number fails the check with `1` before the preset is
 * evaluated, rather than being treated as unset.
 */
object EnvCheckPolicies {
  final case class Options(
    env: String = "prod",
    preset: String = "prod-safe",
    verbose: Boolean = false
  )

  def parseArgs(args: Array[String]): Options =
    args.foldLeft(Options()) { (acc, arg) =>
      if (arg.startsWith("--env=")) acc.copy(env = arg.stripPrefix("--env=").trim.toLowerCase)
      else if (arg.startsWith("--preset=")) acc.copy(preset = arg.stripPrefix("--preset=").trim.toLowerCase)
      else if (arg == "--verbose") acc.copy(verbose = true)
      else acc
    }

  /**
   * Reads a [[ConfigSnapshot]] through `getEnv`.
   *
   * The base URL is `OPENAI_BASE_URL`, except for the generic `openai-compatible` provider -
   * named by `LLM_PROVIDER` or by an `LLM_MODEL=openai-compatible/<model>` prefix - whose
   * endpoint is `OPENAI_COMPATIBLE_BASE_URL`.
   */
  def snapshotFromEnv(getEnv: String => Option[String]): ConfigSnapshot = {
    val provider = getEnv("LLM_PROVIDER").map(_.toLowerCase(Locale.ROOT))
    val model    = getEnv("LLM_MODEL")
    val generic  = s"${OpenAICompatibleConfig.ProviderIdName}/"
    val genericEndpoint =
      provider.contains(OpenAICompatibleConfig.ProviderIdName) ||
        model.exists(_.trim.toLowerCase(Locale.ROOT).startsWith(generic))
    ConfigSnapshot(
      provider = provider,
      model = model,
      maxTokens = getEnv("LLM_MAX_TOKENS").flatMap(PolicyBuilder.parseInt),
      reasoningBudget = getEnv("LLM_REASONING_BUDGET").flatMap(PolicyBuilder.parseInt),
      region = getEnv("LLM_REGION").orElse(getEnv("AZURE_REGION")),
      baseUrl =
        if genericEndpoint then getEnv(OpenAICompatibleConfigKeys.OPENAI_COMPATIBLE_BASE_URL)
        else getEnv("OPENAI_BASE_URL")
    )
  }

  /** One message for each numeric limit that is set (not blank) but cannot be read. */
  private[configpolicy] def invalidNumbers(getEnv: String => Option[String]): List[String] =
    List("LLM_MAX_TOKENS", "LLM_REASONING_BUDGET").flatMap { key =>
      getEnv(key)
        .filter(value => value.trim.nonEmpty && !PolicyBuilder.parseInt(value).exists(_ >= 0))
        .map(value => s"$key is '$value': expected a whole number from 0 to ${Int.MaxValue}")
    }

  // Note: This CLI tool deliberately reads raw env vars for pre-config validation
  // (before Llm4sConfig is available), which is acceptable for a standalone entry point.
  // scalafix:off DisableSyntax.NoSysEnv
  def run(options: Options, getEnv: String => Option[String] = key => sys.env.get(key)): Int =
    // scalafix:on DisableSyntax.NoSysEnv
    DefaultPolicies.getPreset(options.preset) match {
      case None =>
        println(s"Unknown preset '${options.preset}'. Available presets: ${DefaultPolicies.listPresets.mkString(", ")}")
        2
      case Some(policies) =>
        val invalid = invalidNumbers(getEnv)
        if (invalid.nonEmpty) {
          invalid.foreach(println)
          1
        } else evaluate(options, snapshotFromEnv(getEnv), policies)
    }

  private def evaluate(options: Options, snapshot: ConfigSnapshot, policies: List[EnvConfigPolicy]): Int = {
    val result = ConfigPolicyRunner.evaluate(snapshot, options.env, policies)
    println(ConfigPolicyRunner.formatReport(result, options.verbose))
    val nothingChecked = result.results.nonEmpty && result.skipped.size == result.results.size
    if (nothingChecked) {
      println(s"No policy in preset '${options.preset}' applies to env '${options.env}'; nothing was checked.")
      2
    } else if (result.passed) 0
    else 1
  }

  def main(args: Array[String]): Unit = {
    val options = parseArgs(args)
    val code    = run(options)
    sys.exit(code)
  }
}

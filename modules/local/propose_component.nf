process PROPOSE_COMPONENT {
    tag "propose iteration component"
    label 'process_gp_scoring'
    publishDir "${params.outdir}/proposal", mode: 'copy', overwrite: false
    input:
    path state_file, stageAs: 'state.json'
    path observed_exact, stageAs: 'observed_exact.tsv.gz'
    path registry, stageAs: 'registry.tsv'
    path x2601, stageAs: 'X2601.npy'
    path mapping, stageAs: 'mapping.tsv.gz'
    path feature_table, stageAs: 'feature_table.tsv.gz'
    path opt_reuse, stageAs: 'reused_scores.tsv'
    val strategy
    val synthetic
    val bundle_digest
    path frozen_gp, stageAs: 'frozen_gp'
    val frozen_gp_digests
    path strategy_pkg, stageAs: 'experimental/*'
    path lib_pkg, stageAs: 'lib/cache_ehvi'
    path script_bin, stageAs: 'propose_component.py'
    output:
    path 'proposal', emit: dir
    path 'proposal/proposal.json', emit: proposal_json
    path 'propose.log', emit: log
    script:
    def smoke_flag = synthetic ? '--synthetic-smoke' : ''
    def file_flags = synthetic ? '' : '--x2601 X2601.npy --mapping mapping.tsv.gz --feature-table feature_table.tsv.gz'
    def has_reuse = opt_reuse && !(opt_reuse instanceof Collection && opt_reuse.isEmpty()) && opt_reuse.toString().trim() && opt_reuse.toString().trim() != '[]'
    def reuse_flag = has_reuse ? "--reuse-scores reused_scores.tsv" : ""
    def gp_flags = frozen_gp_digests ? "--frozen-gp-dir frozen_gp --frozen-gp-state-sha256 ${frozen_gp_digests[0]} --frozen-gp-metadata-sha256 ${frozen_gp_digests[1]}" : ""
    def py_bin = params.python
    """
    PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '${py_bin}' propose_component.py \
      --state state.json \
      --observed observed_exact.tsv.gz \
      --registry registry.tsv \
      ${file_flags} \
      ${smoke_flag} \
      --acquisition-strategy ${strategy} \
      --bundle-manifest-sha256 ${bundle_digest} \
      --threads ${task.cpus} \
      --budget-seconds ${params.budget_seconds} \
      ${gp_flags} \
      ${reuse_flag} \
      --outdir proposal > propose.log 2>&1
    """
}

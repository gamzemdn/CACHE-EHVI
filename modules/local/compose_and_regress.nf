process COMPOSE_AND_REGRESS {
    tag "regress prior exact rows and compose new unlocks"
    label 'process_matching'
    publishDir "${params.outdir}/composition", mode: 'copy', overwrite: false
    input:
    path state_file, stageAs: 'state.json'
    path proposal_json, stageAs: 'proposal.json'
    path observed_exact, stageAs: 'observed_exact.tsv.gz'
    path component_bundle, stageAs: 'bundle'
    path opt_present, stageAs: 'present_sparse.tsv'
    path opt_absence, stageAs: 'absence_sparse.tsv'
    path opt_work, stageAs: 'component_work.json'
    path extra_artifacts, stageAs: 'extra_artifacts/art????'
    path extra_manifest, stageAs: 'extra_artifacts_manifest.json'
    val bundle_digest
    path lib_pkg, stageAs: 'lib/cache_ehvi'
    path script_bin, stageAs: 'compose_and_regress.py'
    output:
    path 'composition', emit: dir
    path 'composition/iteration_summary.json', emit: summary_json
    path 'compose.log', emit: log
    script:
    def has_p = opt_present && !(opt_present instanceof Collection && opt_present.isEmpty()) && opt_present.toString().trim() && opt_present.toString().trim() != '[]'
    def has_a = opt_absence && !(opt_absence instanceof Collection && opt_absence.isEmpty()) && opt_absence.toString().trim() && opt_absence.toString().trim() != '[]'
    def has_w = opt_work && !(opt_work instanceof Collection && opt_work.isEmpty()) && opt_work.toString().trim() && opt_work.toString().trim() != '[]'
    def has_ex = extra_artifacts && !(extra_artifacts instanceof Collection && extra_artifacts.isEmpty()) && extra_artifacts.toString().trim() && extra_artifacts.toString().trim() != '[]'
    def p_flag = has_p ? "--present-sparse present_sparse.tsv" : ""
    def a_flag = has_a ? "--absence-sparse absence_sparse.tsv" : ""
    def w_flag = has_w ? "--component-work-json component_work.json" : ""
    def ex_flag = has_ex ? "--extra-manifest extra_artifacts_manifest.json --extra-dir extra_artifacts" : ""
    """
    PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '${params.python}' compose_and_regress.py \
      --state state.json \
      --proposal proposal.json \
      --observed observed_exact.tsv.gz \
      --bundle bundle \
      --bundle-manifest-sha256 ${bundle_digest} \
      ${p_flag} \
      ${a_flag} \
      ${w_flag} \
      ${ex_flag} \
      --outdir composition > compose.log 2>&1
    """
}

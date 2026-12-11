process COMMIT_ITERATION {
    tag "two-phase atomic iteration commit"
    label 'process_low'
    publishDir "${params.outdir}/commit", mode: 'copy', overwrite: false
    input:
    path state_file, stageAs: 'state.json'
    path proposal_dir, stageAs: 'proposal_dir'
    path composition_dir, stageAs: 'composition_dir'
    val strategy
    path lib_pkg, stageAs: 'lib/cache_ehvi'
    path script_bin, stageAs: 'commit_iteration.py'
    output:
    path 'iteration_commit', emit: dir
    path 'iteration_commit/state_after.json', emit: state_after
    path 'commit.log', emit: log
    script:
    """
    PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '${params.python}' commit_iteration.py \
      --state state.json \
      --proposal proposal_dir/proposal.json \
      --acquisition-strategy ${strategy} \
      --acquisition-dir proposal_dir/acquisition \
      --composition-dir composition_dir \
      --budget-seconds ${params.budget_seconds} \
      --iteration-dir iteration_commit > commit.log 2>&1
    """
}

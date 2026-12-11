include { PROPOSE_COMPONENT } from '../../modules/local/propose_component'
include { COMPOSE_AND_REGRESS } from '../../modules/local/compose_and_regress'
include { COMMIT_ITERATION } from '../../modules/local/commit_iteration'

workflow ACQUIRE_ONE_FLOW {
    take:
    state_file
    observed_exact
    component_bundle
    registry
    x2601
    mapping
    feature_table
    opt_reuse
    opt_present
    opt_absence
    opt_work
    strategy
    synthetic
    bundle_digest
    frozen_gp
    frozen_gp_digests
    main:
    def state_data = new groovy.json.JsonSlurper().parse(state_file.toFile())
    def extra_files = []
    def manifest_entries = []
    if (state_data.expanded_component_artifacts) {
        def idx = 1
        state_data.expanded_component_artifacts.sort { it.key }.each { cid, art ->
            if (!art.present || !art.absence) error "INCOMPLETE_COMPONENT_ARTIFACTS: ${cid}"
            if (file(art.present, checkIfExists: true) && file(art.absence, checkIfExists: true)) {
                def p_idx = String.format("art%04d", idx++)
                def a_idx = String.format("art%04d", idx++)
                extra_files << file(art.present)
                extra_files << file(art.absence)
                manifest_entries << [component_id: cid, framework: art.framework, present_stage: p_idx, absence_stage: a_idx,
                    present_sha256: art.present_sha256, absence_sha256: art.absence_sha256]
            }
        }
    }
    def manifest_file = file("${workflow.workDir}/extra_artifacts_manifest_${workflow.sessionId}_${state_data.next_iteration}.json")
    manifest_file.parent.mkdirs()
    manifest_file.text = groovy.json.JsonOutput.toJson(manifest_entries)

    PROPOSE_COMPONENT(
        state_file,
        observed_exact,
        registry,
        x2601,
        mapping,
        feature_table,
        opt_reuse,
        strategy,
        synthetic,
        bundle_digest,
        frozen_gp,
        frozen_gp_digests,
        strategy == 'b4_exact' ? [file("${projectDir}/experimental/cache_ehvi_exp", checkIfExists: true)] : [],
        file("${projectDir}/lib/cache_ehvi", checkIfExists: true),
        file("${projectDir}/bin/propose_component.py", checkIfExists: true)
    )
    COMPOSE_AND_REGRESS(
        state_file,
        PROPOSE_COMPONENT.out.proposal_json,
        observed_exact,
        component_bundle,
        opt_present,
        opt_absence,
        opt_work,
        extra_files,
        manifest_file,
        bundle_digest,
        file("${projectDir}/lib/cache_ehvi", checkIfExists: true),
        file("${projectDir}/bin/compose_and_regress.py", checkIfExists: true)
    )
    COMMIT_ITERATION(
        state_file,
        PROPOSE_COMPONENT.out.dir,
        COMPOSE_AND_REGRESS.out.dir,
        strategy,
        file("${projectDir}/lib/cache_ehvi", checkIfExists: true),
        file("${projectDir}/bin/commit_iteration.py", checkIfExists: true)
    )
    emit:
    state_after = COMMIT_ITERATION.out.state_after
    commit_dir = COMMIT_ITERATION.out.dir
}

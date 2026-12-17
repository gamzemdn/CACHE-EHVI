nextflow.enable.dsl = 2

def shellQuote(value) {
    return "'" + value.toString().replace("'", "'\"'\"'") + "'"
}

process GENERIC_PREFLIGHT {
    cache false
    executor 'local'
    tag 'generic config and schema validation'

    input:
    val config_path
    val trusted

    output:
    stdout emit: validated

    script:
    def entry = shellQuote("${projectDir}/bin/run_generic.py")
    def python = shellQuote(params.python)
    def config = shellQuote(config_path)
    def trust_flag = trusted ? '--trust-executables' : ''
    """
    PYTHONDONTWRITEBYTECODE=1 ${python} ${entry} --config ${config} --validate-only ${trust_flag}
    """
}

process GENERIC_OPTIMIZATION {
    cache false
    executor 'local'
    tag 'generic cache-aware optimization'

    input:
    val config_path
    val resume_requested
    val trusted
    val step_limit
    val preflight_ok

    output:
    stdout emit: summary

    script:
    def entry = shellQuote("${projectDir}/bin/run_generic.py")
    def python = shellQuote(params.python)
    def config = shellQuote(config_path)
    def resume_flag = resume_requested ? '--resume' : ''
    def trust_flag = trusted ? '--trust-executables' : ''
    def limit_flag = step_limit ? "--step-limit ${shellQuote(step_limit)}" : ''
    """
    test -n ${shellQuote(preflight_ok.trim())}
    PYTHONDONTWRITEBYTECODE=1 ${python} ${entry} --config ${config} ${resume_flag} ${trust_flag} ${limit_flag}
    """
}

workflow GENERIC_FLOW {
    main:
    if (!params.generic_config) error 'Specify --generic_config with a JSON file'
    def forbiddenLegacy = ['fixture_dir', 'state_file', 'observed_exact', 'component_bundle',
                           'bundle_manifest_sha256', 'acq_registry', 'acq_x2601', 'acq_mapping',
                           'acq_feature_table', 'reuse_scores', 'present_sparse', 'absence_sparse',
                           'component_work_json', 'frozen_gp_dir', 'frozen_gp_state_sha256',
                           'frozen_gp_metadata_sha256']
    def activeLegacy = forbiddenLegacy.findAll { params.containsKey(it) && params[it] != null }
    if (activeLegacy) error "GENERIC_CANNOT_MIX_LEGACY_PARAMS: ${activeLegacy.join(', ')}"
    if (params.python.toString().contains("'") || params.python.toString().contains('\n')) {
        error 'INVALID_PYTHON_EXECUTABLE'
    }
    if (!(params.generic_trust_executables in [true, false])) error 'generic_trust_executables must be boolean'
    if (!(params.generic_validate_only in [true, false])) error 'generic_validate_only must be boolean'
    def stepLimitStr = ''
    if (params.generic_step_limit != null && params.generic_step_limit.toString() != '') {
        def text = params.generic_step_limit.toString().trim()
        if (!text.isInteger()) error 'generic_step_limit must be an integer in [1, 1000]'
        def limitInt = text.toInteger()
        if (limitInt < 1 || limitInt > 1000) error 'generic_step_limit must be an integer in [1, 1000]'
        stepLimitStr = limitInt.toString()
    }
    def config = file(params.generic_config, checkIfExists: true)
    GENERIC_PREFLIGHT(config.toString(), params.generic_trust_executables)
    if (params.generic_validate_only) {
        GENERIC_PREFLIGHT.out.validated.view { it.trim() }
        out_summary = GENERIC_PREFLIGHT.out.validated
    } else {
        GENERIC_OPTIMIZATION(
            config.toString(),
            workflow.resume,
            params.generic_trust_executables,
            stepLimitStr,
            GENERIC_PREFLIGHT.out.validated
        )
        GENERIC_OPTIMIZATION.out.summary.view { it.trim() }
        out_summary = GENERIC_OPTIMIZATION.out.summary
    }

    emit:
    summary = out_summary
}

workflow {
    main:
    GENERIC_FLOW()
}

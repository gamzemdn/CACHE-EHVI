nextflow.enable.dsl = 2

include { ACQUIRE_ONE_FLOW } from './subworkflows/local/acquire_one'
include { GENERIC_FLOW } from './generic'

def digest(input) {
    def md = java.security.MessageDigest.getInstance('SHA-256')
    input.toFile().withInputStream { stream ->
        byte[] buffer = new byte[65536]
        for (int count = stream.read(buffer); count != -1; count = stream.read(buffer)) {
            md.update(buffer, 0, count)
        }
    }
    md.digest().encodeHex().toString()
}

def configureAcquisition(synthetic) {
    if (params.generic_config != null) {
        error 'USE_ENTRY_GENERIC_FOR_GENERIC_CONFIG'
    }
    if (params.generic_trust_executables != false || params.generic_validate_only != false || params.generic_step_limit != null) {
        error 'USE_ENTRY_GENERIC_FOR_GENERIC_OPTIONS'
    }
    if (workflow.profile.tokenize(',').contains('docker') &&
        !(params.docker_image?.toString() ==~ /[^\s@]+@sha256:[0-9a-f]{64}/)) {
        error 'DOCKER_TEMPLATE_REQUIRES_DIGEST_PINNED_IMAGE'
    }
    def strategy = params.acquisition_strategy.toString()
    if (!(strategy in ['b1', 'b4_exact'])) {
        error 'UNKNOWN_ACQUISITION_STRATEGY. Choose b1 or b4_exact.'
    }
    if (params.python.toString().contains("'") || params.python.toString().contains('\n')) {
        error 'INVALID_PYTHON_EXECUTABLE'
    }
    def budget = params.budget_seconds as double
    if (!Double.isFinite(budget) || budget <= 0) error 'INVALID_WORK_BUDGET'
    if ((params.present_sparse == null) != (params.absence_sparse == null)) {
        error 'BOTH_SPARSE_INPUTS_REQUIRED'
    }
    if (params.reuse_scores && (strategy == 'b4_exact' || synthetic)) {
        error 'ARCHIVED_SCORE_REUSE_REQUIRES_PRODUCTION_B1'
    }

    if (synthetic && !params.fixture_dir) error 'SMOKE requires --fixture_dir'
    def fixture = synthetic ? file(params.fixture_dir, checkIfExists: true) : null
    if (synthetic && [params.component_bundle, params.acq_registry, params.acq_x2601,
                      params.acq_mapping, params.acq_feature_table, params.present_sparse,
                      params.absence_sparse].any { it != null }) {
        error 'SMOKE takes its bundle and registry from the generated fixture'
    }
    if (!synthetic && [params.state_file, params.observed_exact, params.component_bundle,
                       params.acq_registry, params.acq_x2601, params.acq_mapping,
                       params.acq_feature_table, params.bundle_manifest_sha256].any { !it }) {
        error 'ACQUIRE_ONE requires state, observations, bundle, trusted bundle digest, registry, X2601, mapping and feature table'
    }

    def state = file(params.state_file ?: fixture.resolve('state.json'), checkIfExists: true)
    def observed = file(params.observed_exact ?: fixture.resolve('observed.tsv'), checkIfExists: true)
    def registry = file(synthetic ? fixture.resolve('registry.tsv') : params.acq_registry, checkIfExists: true)
    def bundle = file(synthetic ? fixture.resolve('bundle') : params.component_bundle, checkIfExists: true)
    def manifest = file(bundle.resolve('manifest.json'), checkIfExists: true)
    def bundleDigest = digest(manifest)
    if (!synthetic && bundleDigest != params.bundle_manifest_sha256.toString()) {
        error 'UNTRUSTED_COMPONENT_BUNDLE_MANIFEST'
    }
    if (synthetic) {
        def trustedFixtureDigest = file("${projectDir}/tests/fixtures/synthetic-bundle.sha256").text.trim()
        if (bundleDigest != trustedFixtureDigest) error 'UNTRUSTED_SYNTHETIC_BUNDLE'
    }

    def spec = new groovy.json.JsonSlurper().parse(manifest.toFile())
    def names = spec.files.keySet() as Set
    def required = ['compose_metrics.py', 'component_cache.zip'] as Set
    if (!names.containsAll(required) || !(names - required).every { it == 'expected_exact.tsv.gz' }) {
        error 'INVALID_COMPONENT_BUNDLE_MANIFEST_FILES'
    }
    spec.files.each { name, expected ->
        def member = file(bundle.resolve(name), checkIfExists: true)
        if (digest(member) != expected) error "COMPONENT_BUNDLE_CONTENT_MISMATCH: ${name}"
    }

    def saved = new groovy.json.JsonSlurper().parse(state.toFile())
    def acquisition = saved.acquisition_checkpoint
    if (saved.containsKey('acquisition_checkpoint') && acquisition?.schema_version != 1) {
        error 'UNSUPPORTED_ACQUISITION_CHECKPOINT'
    }
    if ((acquisition?.strategy ?: 'b1') != strategy) error 'ACQUISITION_STRATEGY_MISMATCH'
    if (saved.status != 'RUNNING') error 'CHECKPOINT_IS_NOT_RUNNING'
    if (acquisition?.observed_sha256 && acquisition.observed_sha256 != digest(observed)) {
        error 'CHECKPOINT_OBSERVED_DIGEST_MISMATCH'
    }

    def gp = []
    def gpDigests = []
    if (params.frozen_gp_dir || params.frozen_gp_state_sha256 || params.frozen_gp_metadata_sha256) {
        if (synthetic || params.reuse_scores || !params.frozen_gp_dir ||
            !params.frozen_gp_state_sha256 || !params.frozen_gp_metadata_sha256) {
            error 'FROZEN_GP_REQUIRES_PRODUCTION_INPUTS_AND_TWO_TRUSTED_DIGESTS'
        }
        def path = file(params.frozen_gp_dir, checkIfExists: true)
        gpDigests = ['gp_state.pt', 'gp_state.meta.json'].collect { digest(file(path.resolve(it), checkIfExists: true)) }
        if (gpDigests != [params.frozen_gp_state_sha256.toString(), params.frozen_gp_metadata_sha256.toString()]) {
            error 'UNTRUSTED_FROZEN_GP_DIGEST'
        }
        gp = [path]
    }
    def x = synthetic ? [] : [file(params.acq_x2601, checkIfExists: true)]
    def mapping = synthetic ? [] : [file(params.acq_mapping, checkIfExists: true)]
    def features = synthetic ? [] : [file(params.acq_feature_table, checkIfExists: true)]
    def archives = params.reuse_scores ? [file(params.reuse_scores, checkIfExists: true)] : []
    def present = params.present_sparse ? [file(params.present_sparse, checkIfExists: true)] : []
    def absence = params.absence_sparse ? [file(params.absence_sparse, checkIfExists: true)] : []
    def work = params.component_work_json ? [file(params.component_work_json, checkIfExists: true)] : []
    def priorArtifacts = (saved.expanded_component_artifacts ?: [:]).sort { it.key }.values()
        .collectMany { art -> ['present', 'absence'].collect { file(art[it], checkIfExists: true) } }
    def inputHashes = ([state, observed, registry, manifest] + x + mapping + features +
        archives + present + absence + work + priorArtifacts).collect { digest(it) } + gpDigests

    def files = ['main.nf', 'nextflow.config', 'envs/linux-x86_64-py311.lock',
        'subworkflows/local/acquire_one.nf', 'modules/local/propose_component.nf',
        'modules/local/compose_and_regress.nf', 'modules/local/commit_iteration.nf',
        'bin/propose_component.py', 'bin/compose_and_regress.py', 'bin/commit_iteration.py']
    ['conf', 'lib/cache_ehvi', 'experimental/cache_ehvi_exp'].each { dir ->
        file("${projectDir}/${dir}").toFile().listFiles().findAll { it.isFile() && (it.name.endsWith('.py') ||
            it.name.endsWith('.config')) }.sort { it.name }.each { files.add("${dir}/${it.name}".toString()) }
    }
    def signature = groovy.json.JsonOutput.toJson([strategy: strategy, synthetic: synthetic, budget: budget,
        python: params.python.toString(), profile: workflow.profile, container: params.docker_image,
        queue: params.slurm_queue, inputs: inputHashes,
        sources: files.collectEntries { name -> [(name): digest(file("${projectDir}/${name}"))] },
        userConfigs: (workflow.configFiles ?: []).collect { digest(it) }])

    // Guard immutable published directories, independent of Nextflow's task cache.
    def out = file(params.outdir).toFile()
    java.nio.file.Files.createDirectories(out.toPath())
    def owner = out.toPath().resolve('acquisition-request.json')
    if (!java.nio.file.Files.exists(owner) && (out.list() as List).any { it != 'acquisition-request.json' }) {
        error 'OUTPUT_DIRECTORY_ALREADY_CONTAINS_UNBOUND_RESULTS'
    }
    def session = workflow.sessionId.toString()
    try {
        def ownerRecord = groovy.json.JsonOutput.toJson([signature: signature, session: session])
        java.nio.file.Files.writeString(owner, ownerRecord, java.nio.file.StandardOpenOption.CREATE_NEW)
    } catch (java.nio.file.FileAlreadyExistsException ignored) {
        if (java.nio.file.Files.isSymbolicLink(owner)) error 'INVALID_OUTPUT_DIRECTORY_REQUEST'
        def ownerRecord = new groovy.json.JsonSlurper().parse(owner.toFile())
        if (ownerRecord.signature != signature) error 'OUTPUT_DIRECTORY_ACQUISITION_REQUEST_MISMATCH'
        def published = out.toPath().resolve('commit/iteration_commit')
        def complete = published.resolve('state_after.json').toFile().isFile()
        if (complete && !workflow.resume) error 'OUTPUT_DIRECTORY_HAS_COMPLETED_COMMIT_USE_RESUME_OR_NEW_OUTPUT'
        if (!workflow.resume || ownerRecord.session != session) error 'OUTPUT_DIRECTORY_RESUME_SESSION_MISMATCH'
        if (complete) {
            def receipt = new groovy.json.JsonSlurper().parse(published.resolve('COMMIT.json').toFile())
            def freeze = published.resolve('scientific_frozen')
            def checksums = freeze.resolve('SHA256.tsv')
            if (receipt.freeze_manifest_sha256 != digest(checksums)) error 'FROZEN_MANIFEST_DIGEST_MISMATCH'
            checksums.toFile().readLines().drop(1).each { row ->
                def (name, expected) = row.split('\t')
                if (name in ['.', '..'] || new File(name).name != name || expected != digest(freeze.resolve(name))) {
                    error "COMMITTED_FREEZE_CHECKSUM_MISMATCH: ${name}"
                }
            }
        }
    }

    [state, observed, bundle, registry, x, mapping, features, archives, present, absence, work,
     strategy, synthetic, bundleDigest, gp, gpDigests]
}

workflow ACQUIRE_ONE {
    main:
    inputs = configureAcquisition(false)
    ACQUIRE_ONE_FLOW(*inputs)
}

workflow SMOKE {
    main:
    inputs = configureAcquisition(true)
    ACQUIRE_ONE_FLOW(*inputs)
}

workflow GENERIC {
    main:
    GENERIC_FLOW()
}

workflow {
    main:
    ACQUIRE_ONE()
}

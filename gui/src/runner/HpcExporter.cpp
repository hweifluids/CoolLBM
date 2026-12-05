#include "HpcExporter.hpp"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QSaveFile>

#include <filesystem>

namespace coollbm::gui {

namespace {

bool writeLfTextFile(const QString& path, const QString& content, QString& error) {
    QSaveFile f(path);
    if (!f.open(QIODevice::WriteOnly)) {
        error = QStringLiteral("Failed to write file: %1").arg(path);
        return false;
    }
    QString lf = content;
    lf.replace(QStringLiteral("\r\n"), QStringLiteral("\n"));
    const QByteArray bytes = lf.toUtf8();
    if (f.write(bytes) != bytes.size() || !f.commit()) {
        error = QStringLiteral("Failed to commit file: %1").arg(path);
        return false;
    }
    return true;
}

QString sanitizeJobName(const QString& name) {
    QString out = name.trimmed();
    out.replace(QRegularExpression(QStringLiteral("[^A-Za-z0-9_.-]+")), QStringLiteral("_"));
    if (out.isEmpty()) out = QStringLiteral("coollbm_job");
    return out.left(48);
}

bool copyAssetIfNeeded(const std::string& rawPath,
                       const std::filesystem::path& baseDir,
                       const QString& assetsDir,
                       bool copyAssets,
                       std::string& rewrittenOut,
                       int& copiedCount) {
    if (rawPath.empty()) return true;
    std::filesystem::path src(rawPath);
    if (!src.is_absolute() && !baseDir.empty()) {
        src = baseDir / src;
    }
    if (!copyAssets) {
        rewrittenOut = rawPath;
        return true;
    }
    const QString srcPath = QString::fromStdString(src.generic_string());
    const QFileInfo fi(srcPath);
    if (!fi.exists() || !fi.isFile()) {
        rewrittenOut = rawPath;
        return true;
    }
    QDir().mkpath(assetsDir);
    const QString destPath = QDir(assetsDir).filePath(fi.fileName());
    if (QFile::exists(destPath)) QFile::remove(destPath);
    if (QFile::copy(srcPath, destPath)) {
        rewrittenOut = (QStringLiteral("assets/") + fi.fileName()).toStdString();
        ++copiedCount;
    } else {
        rewrittenOut = rawPath;
    }
    return true;
}

} // namespace

bool HpcExporter::exportBundle(const SimulationModel& model,
                               const HpcExportOptions& options,
                               QString& summaryOut,
                               QString& error) {
    if (options.targetDir.trimmed().isEmpty()) {
        error = QStringLiteral("Target export directory is empty.");
        return false;
    }
    QDir target(options.targetDir);
    if (!target.exists() && !QDir().mkpath(options.targetDir)) {
        error = QStringLiteral("Failed to create HPC export directory: %1").arg(options.targetDir);
        return false;
    }

    coollbm::generic::CoolLBMDeck deck = model.deck;
    const QString assetsDir = target.filePath(QStringLiteral("assets"));
    int copiedAssets = 0;

    for (auto& face : deck.faces) {
        copyAssetIfNeeded(face.profile_file, deck.base_dir, assetsDir, options.copyExternalAssets, face.profile_file, copiedAssets);
    }
    copyAssetIfNeeded(deck.initial_profile_file, deck.base_dir, assetsDir, options.copyExternalAssets, deck.initial_profile_file, copiedAssets);
    for (auto& g : deck.geometries) {
        if (g.kind == coollbm::generic::GeometryKind::Stl) {
            copyAssetIfNeeded(g.file, deck.base_dir, assetsDir, options.copyExternalAssets, g.file, copiedAssets);
        }
    }
    if (!deck.particles.particle_file.empty()) {
        std::string rewritten;
        copyAssetIfNeeded(deck.particles.particle_file.generic_string(), deck.base_dir, assetsDir, options.copyExternalAssets, rewritten, copiedAssets);
        deck.particles.particle_file = rewritten;
    }
    deck.output_dir = "results";

    const QString deckFile = target.filePath(QStringLiteral("case.coollbm"));
    std::string deckErr;
    if (!coollbm::generic::write_coollbm_deck_toml(deck, deckFile.toStdString(), deckErr)) {
        error = QString::fromStdString(deckErr);
        return false;
    }

    const int splitRanks = static_cast<int>(deck.gpu_split[0] * deck.gpu_split[1] * deck.gpu_split[2]);
    const int nodes = qMax(1, options.nodes);
    const int totalRanks = qMax(splitRanks, qMax(1, options.tasksPerNode * nodes));
    const int tasksPerNode = qMax(1, (totalRanks + nodes - 1) / nodes);
    const int gpusPerNode = qMax(options.gpusPerNode, tasksPerNode);
    const QString jobName = sanitizeJobName(options.jobName.isEmpty() ? QString::fromStdString(deck.case_name) : options.jobName);
    const QString bin = options.remoteBinary.trimmed().isEmpty() ? QStringLiteral("CoolLBM") : options.remoteBinary.trimmed();

    QString slurm;
    slurm += QStringLiteral("#!/usr/bin/env bash\n");
    slurm += QStringLiteral("#SBATCH --job-name=%1\n").arg(jobName);
    if (!options.partition.trimmed().isEmpty()) {
        slurm += QStringLiteral("#SBATCH --partition=%1\n").arg(options.partition.trimmed());
    }
    if (!options.account.trimmed().isEmpty()) {
        slurm += QStringLiteral("#SBATCH --account=%1\n").arg(options.account.trimmed());
    }
    slurm += QStringLiteral("#SBATCH --nodes=%1\n").arg(nodes);
    slurm += QStringLiteral("#SBATCH --ntasks-per-node=%1\n").arg(tasksPerNode);
    slurm += QStringLiteral("#SBATCH --cpus-per-task=%1\n").arg(qMax(1, options.cpusPerTask));
    slurm += QStringLiteral("#SBATCH --gres=gpu:%1\n").arg(gpusPerNode);
    slurm += QStringLiteral("#SBATCH --time=%1\n").arg(options.walltime.trimmed().isEmpty() ? QStringLiteral("12:00:00") : options.walltime.trimmed());
    slurm += QStringLiteral("#SBATCH --output=%x_%j.out\n");
    slurm += QStringLiteral("#SBATCH --error=%x_%j.err\n\n");
    slurm += QStringLiteral("set -euo pipefail\n");
    if (!options.moduleCommands.trimmed().isEmpty()) {
        slurm += options.moduleCommands.trimmed() + QStringLiteral("\n\n");
    }
    if (totalRanks > 1) {
        if (options.cudaAwareMpi) {
            slurm += QStringLiteral("export MPICH_GPU_SUPPORT_ENABLED=1\n");
            slurm += QStringLiteral("export COOLLBM_CUDA_AWARE_MPI=1\n");
        } else {
            slurm += QStringLiteral("export COOLLBM_CUDA_AWARE_MPI=0\n");
        }
        slurm += QStringLiteral("srun --ntasks=%1 \"%2\" case.coollbm --progress=json --telemetry\n").arg(totalRanks).arg(bin);
    } else {
        slurm += QStringLiteral("\"%1\" case.coollbm --progress=json --telemetry\n").arg(bin);
    }
    if (!writeLfTextFile(target.filePath(QStringLiteral("run_slurm.sh")), slurm, error)) return false;

    QString pbs;
    pbs += QStringLiteral("#!/usr/bin/env bash\n");
    pbs += QStringLiteral("#PBS -N %1\n").arg(jobName);
    if (!options.partition.trimmed().isEmpty()) {
        pbs += QStringLiteral("#PBS -q %1\n").arg(options.partition.trimmed());
    }
    if (!options.account.trimmed().isEmpty()) {
        pbs += QStringLiteral("#PBS -A %1\n").arg(options.account.trimmed());
    }
    pbs += QStringLiteral("#PBS -l select=%1:ncpus=%2:mpiprocs=%3:ngpus=%4\n")
               .arg(nodes)
               .arg(tasksPerNode * qMax(1, options.cpusPerTask))
               .arg(tasksPerNode)
               .arg(gpusPerNode);
    pbs += QStringLiteral("#PBS -l walltime=%1\n").arg(options.walltime);
    pbs += QStringLiteral("#PBS -j oe\n\n");
    pbs += QStringLiteral("set -euo pipefail\ncd \"$PBS_O_WORKDIR\"\n");
    if (!options.moduleCommands.trimmed().isEmpty()) {
        pbs += options.moduleCommands.trimmed() + QStringLiteral("\n\n");
    }
    if (totalRanks > 1) {
        if (options.cudaAwareMpi) {
            pbs += QStringLiteral("export MPICH_GPU_SUPPORT_ENABLED=1\n");
            pbs += QStringLiteral("export COOLLBM_CUDA_AWARE_MPI=1\n");
        }
        pbs += QStringLiteral("mpirun -np %1 \"%2\" case.coollbm --progress=json --telemetry\n").arg(totalRanks).arg(bin);
    } else {
        pbs += QStringLiteral("\"%1\" case.coollbm --progress=json --telemetry\n").arg(bin);
    }
    if (!writeLfTextFile(target.filePath(QStringLiteral("run_pbs.sh")), pbs, error)) return false;

    QString localMpi;
    localMpi += QStringLiteral("#!/usr/bin/env bash\nset -euo pipefail\n");
    if (totalRanks > 1) {
        localMpi += QStringLiteral("mpirun -np %1 \"%2\" case.coollbm --progress=json --telemetry\n").arg(totalRanks).arg(bin);
    } else {
        localMpi += QStringLiteral("\"%1\" case.coollbm --progress=json --telemetry\n").arg(bin);
    }
    if (!writeLfTextFile(target.filePath(QStringLiteral("run_local_mpi.sh")), localMpi, error)) return false;

    const SimulationDiagnostics diag = model.computeDiagnostics();
    QString readme;
    readme += QStringLiteral("CoolLBM HPC Submission Bundle\n");
    readme += QStringLiteral("=============================\n\n");
    readme += QStringLiteral("Case: %1\n").arg(QString::fromStdString(deck.case_name));
    readme += QStringLiteral("Grid: %1 x %2 x %3 (%4 base cells, %5 total nested cells)\n")
                  .arg(diag.grid[0]).arg(diag.grid[1]).arg(diag.grid[2])
                  .arg(static_cast<qulonglong>(diag.baseCells))
                  .arg(static_cast<qulonglong>(diag.totalNestedCells));
    readme += QStringLiteral("GPU Split: %1 x %2 x %3 (%4 MPI rank(s))\n")
                  .arg(deck.gpu_split[0]).arg(deck.gpu_split[1]).arg(deck.gpu_split[2]).arg(totalRanks);
    readme += QStringLiteral("Estimated VRAM per GPU: ~%1 MiB\n\n").arg(diag.estimatedVramMiBPerGpu, 0, 'f', 1);
    readme += QStringLiteral("Files:\n");
    readme += QStringLiteral("  - case.coollbm       : Self-contained CoolLBM simulation deck\n");
    readme += QStringLiteral("  - run_slurm.sh       : Slurm GPU submission script (sbatch run_slurm.sh)\n");
    readme += QStringLiteral("  - run_pbs.sh         : PBS/Torque GPU submission script (qsub run_pbs.sh)\n");
    readme += QStringLiteral("  - run_local_mpi.sh   : Direct workstation MPI launch script\n");
    readme += QStringLiteral("  - assets/            : Copied external STL/profile/seed files (%1 file(s))\n\n").arg(copiedAssets);
    readme += QStringLiteral("After completion, download results/ and open output_manifest.json in CoolLBM Desktop.\n");
    if (!writeLfTextFile(target.filePath(QStringLiteral("README_HPC.txt")), readme, error)) return false;

    summaryOut = QStringLiteral("Exported HPC bundle to %1 (case.coollbm, Slurm/PBS/MPI scripts, %2 asset(s), %3 rank(s)).")
                     .arg(options.targetDir)
                     .arg(copiedAssets)
                     .arg(totalRanks);
    return true;
}

} // namespace coollbm::gui

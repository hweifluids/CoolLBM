#include "FieldFunctionEngine.hpp"

#include <vtkCellData.h>
#include <vtkDataArray.h>
#include <vtkFloatArray.h>
#include <vtkGradientFilter.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkProbeFilter.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace coollbm::gui {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kE  = 2.71828182845904523536;

// Closed-form eigenvalues of a real symmetric 3x3 matrix (Smith 1961 / Cardano),
// sorted ascending: eig[0] <= eig[1] <= eig[2]. Returns middle eigenvalue (lambda_2).
double symmetric3x3Lambda2(const double m[3][3]) {
    const double p1 = m[0][1] * m[0][1] + m[0][2] * m[0][2] + m[1][2] * m[1][2];
    if (p1 <= 1.0e-30) {
        double d[3] = {m[0][0], m[1][1], m[2][2]};
        std::sort(d, d + 3);
        return d[1];
    }
    const double q = (m[0][0] + m[1][1] + m[2][2]) / 3.0;
    const double b00 = m[0][0] - q;
    const double b11 = m[1][1] - q;
    const double b22 = m[2][2] - q;
    const double p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1;
    const double p = std::sqrt(p2 / 6.0);
    if (!(p > 0.0) || !std::isfinite(p)) return q;

    const double invP = 1.0 / p;
    const double c00 = b00 * invP;
    const double c11 = b11 * invP;
    const double c22 = b22 * invP;
    const double c01 = m[0][1] * invP;
    const double c02 = m[0][2] * invP;
    const double c12 = m[1][2] * invP;

    const double detB = c00 * (c11 * c22 - c12 * c12)
                      - c01 * (c01 * c22 - c12 * c02)
                      + c02 * (c01 * c12 - c11 * c02);
    const double r = std::clamp(0.5 * detB, -1.0, 1.0);
    const double phi = std::acos(r) / 3.0;

    const double eig1 = q + 2.0 * p * std::cos(phi);
    const double eig3 = q + 2.0 * p * std::cos(phi + (2.0 * kPi / 3.0));
    const double eig2 = 3.0 * q - eig1 - eig3;
    double eigs[3] = {eig1, eig2, eig3};
    std::sort(eigs, eigs + 3);
    return eigs[1];
}

vtkSmartPointer<vtkDataSet> shallowClone(vtkDataSet* input) {
    if (!input) return nullptr;
    vtkSmartPointer<vtkDataSet> out;
    out.TakeReference(input->NewInstance());
    out->ShallowCopy(input);
    return out;
}

vtkDataArray* findArrayCaseInsensitive(vtkPointData* pd, const QString& name) {
    if (!pd || name.isEmpty()) return nullptr;
    if (vtkDataArray* exact = pd->GetArray(name.toUtf8().constData())) return exact;
    for (int i = 0; i < pd->GetNumberOfArrays(); ++i) {
        vtkDataArray* a = pd->GetArray(i);
        if (a && a->GetName() && QString::fromUtf8(a->GetName()).compare(name, Qt::CaseInsensitive) == 0) {
            return a;
        }
    }
    return nullptr;
}

bool ensureGradientFields(vtkSmartPointer<vtkDataSet>& ds,
                          bool needVorticity,
                          bool needQCriterion,
                          bool needDivergence,
                          bool needStrainOrLambda2) {
    if (!ds || !ds->GetPointData()) return false;
    const QString velName = FieldFunctionEngine::findVelocityArrayName(ds);
    if (velName.isEmpty()) return false;

    vtkPointData* pd = ds->GetPointData();
    const bool haveVort = !needVorticity || findArrayCaseInsensitive(pd, QStringLiteral("Vorticity")) != nullptr;
    const bool haveQ = !needQCriterion || findArrayCaseInsensitive(pd, QStringLiteral("Q-Criterion")) != nullptr;
    const bool haveDiv = !needDivergence || findArrayCaseInsensitive(pd, QStringLiteral("Divergence")) != nullptr;
    const bool haveGrad = !needStrainOrLambda2 || findArrayCaseInsensitive(pd, QStringLiteral("_VelocityGradient")) != nullptr;
    if (haveVort && haveQ && haveDiv && haveGrad) return true;

    vtkNew<vtkGradientFilter> grad;
    grad->SetInputData(ds);
    grad->SetInputScalars(vtkDataObject::FIELD_ASSOCIATION_POINTS, velName.toUtf8().constData());
    grad->SetComputeGradient(needStrainOrLambda2 ? 1 : 0);
    grad->SetResultArrayName("_VelocityGradient");
    grad->SetComputeVorticity(1);
    grad->SetVorticityArrayName("Vorticity");
    grad->SetComputeQCriterion(1);
    grad->SetQCriterionArrayName("Q-Criterion");
    grad->SetComputeDivergence(1);
    grad->SetDivergenceArrayName("Divergence");
    grad->Update();
    if (auto* out = vtkDataSet::SafeDownCast(grad->GetOutput())) {
        ds = shallowClone(out);
        return true;
    }
    return false;
}

void computeStrainAndLambda2(vtkDataSet* ds, bool wantStrain, bool wantLambda2) {
    if (!ds || !ds->GetPointData()) return;
    vtkPointData* pd = ds->GetPointData();
    vtkDataArray* gradArr = findArrayCaseInsensitive(pd, QStringLiteral("_VelocityGradient"));
    if (!gradArr || gradArr->GetNumberOfComponents() < 9) return;

    const vtkIdType nPts = ds->GetNumberOfPoints();
    vtkSmartPointer<vtkFloatArray> strainArr;
    vtkSmartPointer<vtkFloatArray> lam2Arr;
    if (wantStrain && !findArrayCaseInsensitive(pd, QStringLiteral("Strain Rate"))) {
        strainArr = vtkSmartPointer<vtkFloatArray>::New();
        strainArr->SetName("Strain Rate");
        strainArr->SetNumberOfComponents(1);
        strainArr->SetNumberOfTuples(nPts);
    }
    if (wantLambda2 && !findArrayCaseInsensitive(pd, QStringLiteral("Lambda2"))) {
        lam2Arr = vtkSmartPointer<vtkFloatArray>::New();
        lam2Arr->SetName("Lambda2");
        lam2Arr->SetNumberOfComponents(1);
        lam2Arr->SetNumberOfTuples(nPts);
    }
    if (!strainArr && !lam2Arr) return;

    double g[9] = {0.0};
    for (vtkIdType i = 0; i < nPts; ++i) {
        gradArr->GetTuple(i, g);
        // VTK gradient layout for vector (u,v,w):
        // g[0]=du/dx, g[1]=du/dy, g[2]=du/dz,
        // g[3]=dv/dx, g[4]=dv/dy, g[5]=dv/dz,
        // g[6]=dw/dx, g[7]=dw/dy, g[8]=dw/dz
        const double J[3][3] = {
            {g[0], g[1], g[2]},
            {g[3], g[4], g[5]},
            {g[6], g[7], g[8]}
        };
        double S[3][3], O[3][3];
        double sNormSq = 0.0;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                S[r][c] = 0.5 * (J[r][c] + J[c][r]);
                O[r][c] = 0.5 * (J[r][c] - J[c][r]);
                sNormSq += S[r][c] * S[r][c];
            }
        }
        if (strainArr) {
            strainArr->SetValue(i, static_cast<float>(std::sqrt(2.0 * sNormSq)));
        }
        if (lam2Arr) {
            double M[3][3] = {{0.0}};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < 3; ++k) {
                        acc += S[r][k] * S[k][c] + O[r][k] * O[k][c];
                    }
                    M[r][c] = acc;
                }
            }
            lam2Arr->SetValue(i, static_cast<float>(symmetric3x3Lambda2(M)));
        }
    }
    if (strainArr) pd->AddArray(strainArr);
    if (lam2Arr) pd->AddArray(lam2Arr);
}

void computePressureAndMachFields(vtkDataSet* ds,
                                  const FieldReferenceParams& ref,
                                  bool wantStaticP,
                                  bool wantCp,
                                  bool wantTotalP,
                                  bool wantMach) {
    if (!ds || !ds->GetPointData()) return;
    vtkPointData* pd = ds->GetPointData();
    const vtkIdType nPts = ds->GetNumberOfPoints();
    vtkDataArray* rhoArr = findArrayCaseInsensitive(pd, FieldFunctionEngine::findDensityArrayName(ds));
    vtkDataArray* velArr = findArrayCaseInsensitive(pd, FieldFunctionEngine::findVelocityArrayName(ds));

    vtkSmartPointer<vtkFloatArray> pArr;
    vtkSmartPointer<vtkFloatArray> cpArr;
    vtkSmartPointer<vtkFloatArray> ptArr;
    vtkSmartPointer<vtkFloatArray> maArr;

    if (wantStaticP && rhoArr && !findArrayCaseInsensitive(pd, QStringLiteral("Static Pressure"))) {
        pArr = vtkSmartPointer<vtkFloatArray>::New();
        pArr->SetName("Static Pressure");
        pArr->SetNumberOfTuples(nPts);
    }
    if (wantCp && rhoArr && !findArrayCaseInsensitive(pd, QStringLiteral("Pressure Coefficient"))) {
        cpArr = vtkSmartPointer<vtkFloatArray>::New();
        cpArr->SetName("Pressure Coefficient");
        cpArr->SetNumberOfTuples(nPts);
    }
    if (wantTotalP && rhoArr && velArr && !findArrayCaseInsensitive(pd, QStringLiteral("Total Pressure"))) {
        ptArr = vtkSmartPointer<vtkFloatArray>::New();
        ptArr->SetName("Total Pressure");
        ptArr->SetNumberOfTuples(nPts);
    }
    if (wantMach && velArr && !findArrayCaseInsensitive(pd, QStringLiteral("Local Mach"))) {
        maArr = vtkSmartPointer<vtkFloatArray>::New();
        maArr->SetName("Local Mach");
        maArr->SetNumberOfTuples(nPts);
    }
    if (!pArr && !cpArr && !ptArr && !maArr) return;

    const double invQInf = 1.0 / std::max(1.0e-12, ref.qInf);
    const double invCs = 1.0 / std::max(1.0e-12, ref.cs);

    double v[3] = {0.0, 0.0, 0.0};
    for (vtkIdType i = 0; i < nPts; ++i) {
        const double rho = rhoArr ? rhoArr->GetComponent(i, 0) : ref.rhoRef;
        const double pStat = ref.cs2 * (rho - ref.rhoRef);
        double u2 = 0.0;
        if (velArr) {
            velArr->GetTuple(i, v);
            u2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        }
        if (pArr) pArr->SetValue(i, static_cast<float>(pStat));
        if (cpArr) cpArr->SetValue(i, static_cast<float>(pStat * invQInf));
        if (ptArr) ptArr->SetValue(i, static_cast<float>(pStat + 0.5 * rho * u2));
        if (maArr) maArr->SetValue(i, static_cast<float>(std::sqrt(u2) * invCs));
    }

    if (pArr) pd->AddArray(pArr);
    if (cpArr) pd->AddArray(cpArr);
    if (ptArr) pd->AddArray(ptArr);
    if (maArr) pd->AddArray(maArr);
}

// ---------------------------------------------------------------------------
// Fast Compiled Recursive-Descent Mathematical Expression Engine
// ---------------------------------------------------------------------------

enum class ExprTokenKind {
    End,
    Number,
    Ident,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma
};

struct ExprToken {
    ExprTokenKind kind = ExprTokenKind::End;
    double number = 0.0;
    std::string text;
};

struct ExprEvalContext {
    double ux = 0.0, uy = 0.0, uz = 0.0, uMag = 0.0;
    double rho = 1.0, p = 0.0, cp = 0.0, pTotal = 0.0, mach = 0.0, temp = 0.0;
    double x = 0.0, y = 0.0, z = 0.0;
    double vortX = 0.0, vortY = 0.0, vortZ = 0.0, vortMag = 0.0;
    double qCrit = 0.0, strainRate = 0.0, lambda2 = 0.0;
    double uRef = 1.0, rhoRef = 1.0, cs = 1.0, qInf = 0.5;
    std::vector<double> extraArrayValues;
};

struct ExprNode {
    enum class Kind {
        Const,
        Var,
        ExtraArray,
        Neg,
        Add,
        Sub,
        Mul,
        Div,
        Pow,
        Fn1,
        Fn2,
        Fn3
    };
    Kind kind = Kind::Const;
    double constVal = 0.0;
    int varSlot = -1;
    std::string fnName;
    std::unique_ptr<ExprNode> a;
    std::unique_ptr<ExprNode> b;
    std::unique_ptr<ExprNode> c;

    double eval(const ExprEvalContext& ctx) const {
        switch (kind) {
        case Kind::Const: return constVal;
        case Kind::ExtraArray:
            return (varSlot >= 0 && varSlot < static_cast<int>(ctx.extraArrayValues.size()))
                ? ctx.extraArrayValues[static_cast<std::size_t>(varSlot)] : 0.0;
        case Kind::Var:
            switch (varSlot) {
            case 0: return ctx.ux;
            case 1: return ctx.uy;
            case 2: return ctx.uz;
            case 3: return ctx.uMag;
            case 4: return ctx.rho;
            case 5: return ctx.p;
            case 6: return ctx.cp;
            case 7: return ctx.pTotal;
            case 8: return ctx.mach;
            case 9: return ctx.temp;
            case 10: return ctx.x;
            case 11: return ctx.y;
            case 12: return ctx.z;
            case 13: return ctx.vortX;
            case 14: return ctx.vortY;
            case 15: return ctx.vortZ;
            case 16: return ctx.vortMag;
            case 17: return ctx.qCrit;
            case 18: return ctx.strainRate;
            case 19: return ctx.lambda2;
            case 20: return ctx.uRef;
            case 21: return ctx.rhoRef;
            case 22: return ctx.cs;
            case 23: return ctx.qInf;
            default: return 0.0;
            }
        case Kind::Neg: return -a->eval(ctx);
        case Kind::Add: return a->eval(ctx) + b->eval(ctx);
        case Kind::Sub: return a->eval(ctx) - b->eval(ctx);
        case Kind::Mul: return a->eval(ctx) * b->eval(ctx);
        case Kind::Div: {
            const double denom = b->eval(ctx);
            return (std::fabs(denom) > 1.0e-30) ? (a->eval(ctx) / denom) : 0.0;
        }
        case Kind::Pow: return std::pow(a->eval(ctx), b->eval(ctx));
        case Kind::Fn1: {
            const double v = a->eval(ctx);
            if (fnName == "sqrt")  return std::sqrt(std::max(0.0, v));
            if (fnName == "abs")   return std::fabs(v);
            if (fnName == "sin")   return std::sin(v);
            if (fnName == "cos")   return std::cos(v);
            if (fnName == "tan")   return std::tan(v);
            if (fnName == "asin")  return std::asin(std::clamp(v, -1.0, 1.0));
            if (fnName == "acos")  return std::acos(std::clamp(v, -1.0, 1.0));
            if (fnName == "atan")  return std::atan(v);
            if (fnName == "exp")   return std::exp(std::clamp(v, -80.0, 80.0));
            if (fnName == "log")   return (v > 1.0e-30) ? std::log(v) : -69.0;
            if (fnName == "log10") return (v > 1.0e-30) ? std::log10(v) : -30.0;
            if (fnName == "floor") return std::floor(v);
            if (fnName == "ceil")  return std::ceil(v);
            return v;
        }
        case Kind::Fn2: {
            const double v1 = a->eval(ctx);
            const double v2 = b->eval(ctx);
            if (fnName == "min")   return std::min(v1, v2);
            if (fnName == "max")   return std::max(v1, v2);
            if (fnName == "pow")   return std::pow(v1, v2);
            if (fnName == "atan2") return std::atan2(v1, v2);
            return v1;
        }
        case Kind::Fn3: {
            const double v1 = a->eval(ctx);
            const double v2 = b->eval(ctx);
            const double v3 = c->eval(ctx);
            if (fnName == "clamp") return std::clamp(v1, std::min(v2, v3), std::max(v2, v3));
            return v1;
        }
        }
        return 0.0;
    }
};

struct CompiledExpression {
    std::unique_ptr<ExprNode> root;
    bool needVorticity = false;
    bool needQCriterion = false;
    bool needStrain = false;
    bool needLambda2 = false;
    std::vector<QString> extraArrayNames;
};

int builtinVarSlot(const std::string& lowerName) {
    if (lowerName == "ux" || lowerName == "u") return 0;
    if (lowerName == "uy" || lowerName == "v") return 1;
    if (lowerName == "uz" || lowerName == "w") return 2;
    if (lowerName == "u_mag" || lowerName == "umag" || lowerName == "speed") return 3;
    if (lowerName == "rho" || lowerName == "density") return 4;
    if (lowerName == "p" || lowerName == "pressure") return 5;
    if (lowerName == "cp") return 6;
    if (lowerName == "p_total" || lowerName == "p0") return 7;
    if (lowerName == "mach" || lowerName == "ma") return 8;
    if (lowerName == "t" || lowerName == "temp" || lowerName == "temperature") return 9;
    if (lowerName == "x") return 10;
    if (lowerName == "y") return 11;
    if (lowerName == "z") return 12;
    if (lowerName == "vort_x" || lowerName == "wx") return 13;
    if (lowerName == "vort_y" || lowerName == "wy") return 14;
    if (lowerName == "vort_z" || lowerName == "wz") return 15;
    if (lowerName == "vort_mag" || lowerName == "vorticity") return 16;
    if (lowerName == "q_crit" || lowerName == "q") return 17;
    if (lowerName == "strain_rate" || lowerName == "strain") return 18;
    if (lowerName == "lambda2") return 19;
    if (lowerName == "u_ref" || lowerName == "uref") return 20;
    if (lowerName == "rho_ref" || lowerName == "rhoref") return 21;
    if (lowerName == "cs") return 22;
    if (lowerName == "q_inf" || lowerName == "qinf") return 23;
    return -1;
}

class ExprParser {
public:
    ExprParser(const std::string& src,
               vtkPointData* optionalPd,
               const QStringList& extraKnownFields = {})
        : src_(src), pd_(optionalPd), extraKnownFields_(extraKnownFields) {}

    bool parse(CompiledExpression& out, QString& error) {
        if (!tokenize(error)) return false;
        pos_ = 0;
        out.root = parseAddSub(out, error);
        if (!out.root) return false;
        if (peek().kind != ExprTokenKind::End) {
            error = QStringLiteral("Unexpected trailing token '%1' in expression.")
                        .arg(QString::fromStdString(peek().text));
            return false;
        }
        return true;
    }

private:
    bool tokenize(QString& error) {
        tokens_.clear();
        std::size_t i = 0;
        while (i < src_.size()) {
            const char ch = src_[i];
            if (std::isspace(static_cast<unsigned char>(ch))) { ++i; continue; }
            if (std::isdigit(static_cast<unsigned char>(ch)) ||
                (ch == '.' && i + 1 < src_.size() && std::isdigit(static_cast<unsigned char>(src_[i + 1])))) {
                const char* start = src_.c_str() + i;
                char* endPtr = nullptr;
                const double val = std::strtod(start, &endPtr);
                if (endPtr == start) {
                    error = QStringLiteral("Invalid number in expression.");
                    return false;
                }
                ExprToken tok;
                tok.kind = ExprTokenKind::Number;
                tok.number = val;
                tok.text.assign(start, static_cast<std::size_t>(endPtr - start));
                tokens_.push_back(std::move(tok));
                i = static_cast<std::size_t>(endPtr - src_.c_str());
                continue;
            }
            if (std::isalpha(static_cast<unsigned char>(ch)) || ch == '_') {
                const std::size_t s = i;
                while (i < src_.size() &&
                       (std::isalnum(static_cast<unsigned char>(src_[i])) || src_[i] == '_')) {
                    ++i;
                }
                ExprToken tok;
                tok.kind = ExprTokenKind::Ident;
                tok.text = src_.substr(s, i - s);
                tokens_.push_back(std::move(tok));
                continue;
            }
            ExprToken tok;
            tok.text = std::string(1, ch);
            switch (ch) {
            case '+': tok.kind = ExprTokenKind::Plus; break;
            case '-': tok.kind = ExprTokenKind::Minus; break;
            case '*': tok.kind = ExprTokenKind::Star; break;
            case '/': tok.kind = ExprTokenKind::Slash; break;
            case '^': tok.kind = ExprTokenKind::Caret; break;
            case '(': tok.kind = ExprTokenKind::LParen; break;
            case ')': tok.kind = ExprTokenKind::RParen; break;
            case ',': tok.kind = ExprTokenKind::Comma; break;
            default:
                error = QStringLiteral("Unexpected character '%1' in expression.").arg(QChar(ch));
                return false;
            }
            tokens_.push_back(std::move(tok));
            ++i;
        }
        tokens_.push_back(ExprToken{ExprTokenKind::End, 0.0, ""});
        return true;
    }

    const ExprToken& peek() const { return tokens_[pos_]; }
    const ExprToken& consume() { return tokens_[pos_++]; }

    std::unique_ptr<ExprNode> parseAddSub(CompiledExpression& out, QString& error) {
        auto lhs = parseMulDiv(out, error);
        if (!lhs) return nullptr;
        while (peek().kind == ExprTokenKind::Plus || peek().kind == ExprTokenKind::Minus) {
            const ExprTokenKind op = consume().kind;
            auto rhs = parseMulDiv(out, error);
            if (!rhs) return nullptr;
            auto node = std::make_unique<ExprNode>();
            node->kind = (op == ExprTokenKind::Plus) ? ExprNode::Kind::Add : ExprNode::Kind::Sub;
            node->a = std::move(lhs);
            node->b = std::move(rhs);
            lhs = std::move(node);
        }
        return lhs;
    }

    std::unique_ptr<ExprNode> parseMulDiv(CompiledExpression& out, QString& error) {
        auto lhs = parseUnary(out, error);
        if (!lhs) return nullptr;
        while (peek().kind == ExprTokenKind::Star || peek().kind == ExprTokenKind::Slash) {
            const ExprTokenKind op = consume().kind;
            auto rhs = parseUnary(out, error);
            if (!rhs) return nullptr;
            auto node = std::make_unique<ExprNode>();
            node->kind = (op == ExprTokenKind::Star) ? ExprNode::Kind::Mul : ExprNode::Kind::Div;
            node->a = std::move(lhs);
            node->b = std::move(rhs);
            lhs = std::move(node);
        }
        return lhs;
    }

    std::unique_ptr<ExprNode> parseUnary(CompiledExpression& out, QString& error) {
        if (peek().kind == ExprTokenKind::Plus) {
            consume();
            return parseUnary(out, error);
        }
        if (peek().kind == ExprTokenKind::Minus) {
            consume();
            auto inner = parseUnary(out, error);
            if (!inner) return nullptr;
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Neg;
            node->a = std::move(inner);
            return node;
        }
        return parsePower(out, error);
    }

    std::unique_ptr<ExprNode> parsePower(CompiledExpression& out, QString& error) {
        auto base = parsePrimary(out, error);
        if (!base) return nullptr;
        if (peek().kind == ExprTokenKind::Caret) {
            consume();
            auto expNode = parseUnary(out, error); // right-associative, permits 2^-3 and -x^2 = -(x^2)
            if (!expNode) return nullptr;
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Pow;
            node->a = std::move(base);
            node->b = std::move(expNode);
            return node;
        }
        return base;
    }

    std::unique_ptr<ExprNode> parsePrimary(CompiledExpression& out, QString& error) {
        const ExprToken tok = peek();
        if (tok.kind == ExprTokenKind::Number) {
            consume();
            auto node = std::make_unique<ExprNode>();
            node->kind = ExprNode::Kind::Const;
            node->constVal = tok.number;
            return node;
        }
        if (tok.kind == ExprTokenKind::LParen) {
            consume();
            auto inner = parseAddSub(out, error);
            if (!inner) return nullptr;
            if (peek().kind != ExprTokenKind::RParen) {
                error = QStringLiteral("Missing closing parenthesis ')' in expression.");
                return nullptr;
            }
            consume();
            return inner;
        }
        if (tok.kind == ExprTokenKind::Ident) {
            consume();
            std::string lower = tok.text;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

            // Function call
            if (peek().kind == ExprTokenKind::LParen) {
                consume();
                std::vector<std::unique_ptr<ExprNode>> args;
                if (peek().kind != ExprTokenKind::RParen) {
                    while (true) {
                        auto arg = parseAddSub(out, error);
                        if (!arg) return nullptr;
                        args.push_back(std::move(arg));
                        if (peek().kind == ExprTokenKind::Comma) {
                            consume();
                            continue;
                        }
                        break;
                    }
                }
                if (peek().kind != ExprTokenKind::RParen) {
                    error = QStringLiteral("Missing closing ')' for function '%1'.").arg(QString::fromStdString(tok.text));
                    return nullptr;
                }
                consume();

                static const std::set<std::string> kFn1 = {
                    "sqrt", "abs", "sin", "cos", "tan", "asin", "acos", "atan",
                    "exp", "log", "log10", "floor", "ceil"
                };
                static const std::set<std::string> kFn2 = {"min", "max", "pow", "atan2"};
                if (kFn1.count(lower)) {
                    if (args.size() != 1u) {
                        error = QStringLiteral("Function '%1' expects 1 argument.").arg(QString::fromStdString(tok.text));
                        return nullptr;
                    }
                    auto node = std::make_unique<ExprNode>();
                    node->kind = ExprNode::Kind::Fn1;
                    node->fnName = lower;
                    node->a = std::move(args[0]);
                    return node;
                }
                if (kFn2.count(lower)) {
                    if (args.size() != 2u) {
                        error = QStringLiteral("Function '%1' expects 2 arguments.").arg(QString::fromStdString(tok.text));
                        return nullptr;
                    }
                    auto node = std::make_unique<ExprNode>();
                    node->kind = ExprNode::Kind::Fn2;
                    node->fnName = lower;
                    node->a = std::move(args[0]);
                    node->b = std::move(args[1]);
                    return node;
                }
                if (lower == "clamp") {
                    if (args.size() != 3u) {
                        error = QStringLiteral("Function 'clamp' expects 3 arguments: clamp(x, min, max).");
                        return nullptr;
                    }
                    auto node = std::make_unique<ExprNode>();
                    node->kind = ExprNode::Kind::Fn3;
                    node->fnName = lower;
                    node->a = std::move(args[0]);
                    node->b = std::move(args[1]);
                    node->c = std::move(args[2]);
                    return node;
                }
                error = QStringLiteral("Unknown function '%1' in expression.").arg(QString::fromStdString(tok.text));
                return nullptr;
            }

            // Built-in constants
            if (lower == "pi") {
                auto node = std::make_unique<ExprNode>();
                node->kind = ExprNode::Kind::Const;
                node->constVal = kPi;
                return node;
            }
            if (lower == "e") {
                auto node = std::make_unique<ExprNode>();
                node->kind = ExprNode::Kind::Const;
                node->constVal = kE;
                return node;
            }

            // Built-in flow variables
            const int slot = builtinVarSlot(lower);
            if (slot >= 0) {
                if (slot >= 13 && slot <= 16) out.needVorticity = true;
                if (slot == 17) out.needQCriterion = true;
                if (slot == 18) out.needStrain = true;
                if (slot == 19) out.needLambda2 = true;
                auto node = std::make_unique<ExprNode>();
                node->kind = ExprNode::Kind::Var;
                node->varSlot = slot;
                return node;
            }

            // Optional direct lookup of any existing point array in the dataset or known field list
            const QString qName = QString::fromStdString(tok.text);
            bool foundExtra = (pd_ && findArrayCaseInsensitive(pd_, qName) != nullptr);
            if (!foundExtra && !extraKnownFields_.isEmpty()) {
                for (const QString& kf : extraKnownFields_) {
                    if (kf.compare(qName, Qt::CaseInsensitive) == 0) {
                        foundExtra = true;
                        break;
                    }
                }
            }
            if (foundExtra) {
                int extraSlot = -1;
                for (int k = 0; k < static_cast<int>(out.extraArrayNames.size()); ++k) {
                    if (out.extraArrayNames[static_cast<std::size_t>(k)].compare(qName, Qt::CaseInsensitive) == 0) {
                        extraSlot = k;
                        break;
                    }
                }
                if (extraSlot < 0) {
                    extraSlot = static_cast<int>(out.extraArrayNames.size());
                    out.extraArrayNames.push_back(qName);
                }
                auto node = std::make_unique<ExprNode>();
                node->kind = ExprNode::Kind::ExtraArray;
                node->varSlot = extraSlot;
                return node;
            }

            error = QStringLiteral("Unknown variable '%1'. Supported: ux, uy, uz, u_mag, rho, p, cp, p_total, mach, T, x, y, z, vort_mag, q_crit, strain_rate, lambda2, U_ref, rho_ref, cs, q_inf.")
                        .arg(QString::fromStdString(tok.text));
            return nullptr;
        }

        error = QStringLiteral("Unexpected token '%1' in expression.")
                    .arg(tok.text.empty() ? QStringLiteral("<end>") : QString::fromStdString(tok.text));
        return nullptr;
    }

    std::string src_;
    vtkPointData* pd_ = nullptr;
    QStringList extraKnownFields_;
    std::vector<ExprToken> tokens_;
    std::size_t pos_ = 0;
};

} // namespace

FieldReferenceParams FieldFunctionEngine::referenceParams(const coollbm::generic::CoolLBMDeck& deck) {
    FieldReferenceParams ref;
    ref.isSi = (deck.unit_mode == coollbm::generic::UnitMode::SI);
    if (!ref.isSi) {
        ref.rhoRef = 1.0;
        ref.uRef = std::max(1.0e-6, deck.lbm_reference_velocity);
        ref.cs2 = 1.0 / 3.0;
        ref.cs = std::sqrt(ref.cs2);
        ref.qInf = std::max(1.0e-12, 0.5 * ref.rhoRef * ref.uRef * ref.uRef);
        return ref;
    }

    ref.rhoRef = (deck.density > 0.0) ? deck.density : 1.225;
    ref.uRef = (deck.reference_velocity > 0.0) ? deck.reference_velocity : 1.0;
    const double uLbm = (deck.lbm_reference_velocity > 0.0) ? deck.lbm_reference_velocity : 0.08;
    const double cLat = ref.uRef / uLbm;
    ref.cs2 = (cLat * cLat) / 3.0;
    ref.cs = std::sqrt(ref.cs2);
    ref.qInf = std::max(1.0e-12, 0.5 * ref.rhoRef * ref.uRef * ref.uRef);
    return ref;
}

QStringList FieldFunctionEngine::builtinDerivedFieldNames() {
    return {
        QStringLiteral("Static Pressure"),
        QStringLiteral("Pressure Coefficient"),
        QStringLiteral("Total Pressure"),
        QStringLiteral("Local Mach"),
        QStringLiteral("Vorticity"),
        QStringLiteral("Q-Criterion"),
        QStringLiteral("Lambda2"),
        QStringLiteral("Strain Rate"),
        QStringLiteral("Divergence"),
        QStringLiteral("Velocity Fluctuation")
    };
}

QString FieldFunctionEngine::fieldUnit(const QString& fieldName,
                                       const coollbm::generic::CoolLBMDeck& deck,
                                       const QVector<UserFieldFunctionSpec>& userFns) {
    for (const auto& uf : userFns) {
        if (uf.name.compare(fieldName, Qt::CaseInsensitive) == 0) {
            return uf.unit;
        }
    }
    const bool si = (deck.unit_mode == coollbm::generic::UnitMode::SI);
    const QString k = fieldName.trimmed().toLower();
    if (k.contains(QStringLiteral("velocity")) || k == QStringLiteral("u") ||
        k == QStringLiteral("u_avg") || k.contains(QStringLiteral("speed"))) {
        return si ? QStringLiteral("m/s") : QStringLiteral("lu/ts");
    }
    if (k == QStringLiteral("rho") || k == QStringLiteral("rho_avg") || k == QStringLiteral("density")) {
        return si ? QStringLiteral("kg/m^3") : QStringLiteral("lu");
    }
    if (k == QStringLiteral("static pressure") || k == QStringLiteral("total pressure") ||
        k == QStringLiteral("delta_pressure")) {
        return si ? QStringLiteral("Pa") : QStringLiteral("lu");
    }
    if (k == QStringLiteral("pressure coefficient") || k == QStringLiteral("cp") ||
        k == QStringLiteral("local mach") || k == QStringLiteral("ti")) {
        return QStringLiteral("-");
    }
    if (k == QStringLiteral("vorticity") || k == QStringLiteral("strain rate") ||
        k == QStringLiteral("divergence")) {
        return si ? QStringLiteral("1/s") : QStringLiteral("1/ts");
    }
    if (k == QStringLiteral("q-criterion") || k == QStringLiteral("lambda2")) {
        return si ? QStringLiteral("1/s^2") : QStringLiteral("1/ts^2");
    }
    if (k == QStringLiteral("tke")) {
        return si ? QStringLiteral("m^2/s^2") : QStringLiteral("lu^2/ts^2");
    }
    if (k == QStringLiteral("tls")) {
        return si ? QStringLiteral("m") : QStringLiteral("lu");
    }
    if (k.contains(QStringLiteral("temp")) || k == QStringLiteral("t")) {
        return si ? QStringLiteral("K") : QStringLiteral("lu");
    }
    return {};
}

QString FieldFunctionEngine::findVelocityArrayName(vtkDataSet* ds) {
    if (!ds || !ds->GetPointData()) return {};
    vtkPointData* pd = ds->GetPointData();
    static const QStringList kNames = {
        QStringLiteral("velocity"),
        QStringLiteral("u_avg"),
        QStringLiteral("u"),
        QStringLiteral("delta_velocity")
    };
    for (const QString& n : kNames) {
        if (vtkDataArray* a = findArrayCaseInsensitive(pd, n)) {
            if (a->GetNumberOfComponents() >= 3) return QString::fromUtf8(a->GetName());
        }
    }
    for (int i = 0; i < pd->GetNumberOfArrays(); ++i) {
        vtkDataArray* a = pd->GetArray(i);
        if (a && a->GetName() && a->GetNumberOfComponents() == 3) {
            const QString n = QString::fromUtf8(a->GetName());
            if (n.compare(QStringLiteral("Vorticity"), Qt::CaseInsensitive) != 0) return n;
        }
    }
    return {};
}

QString FieldFunctionEngine::findDensityArrayName(vtkDataSet* ds) {
    if (!ds || !ds->GetPointData()) return {};
    vtkPointData* pd = ds->GetPointData();
    for (const QString& n : {QStringLiteral("rho"), QStringLiteral("rho_avg"), QStringLiteral("density")}) {
        if (vtkDataArray* a = findArrayCaseInsensitive(pd, n)) {
            return QString::fromUtf8(a->GetName());
        }
    }
    return {};
}

QString FieldFunctionEngine::findTemperatureArrayName(vtkDataSet* ds) {
    if (!ds || !ds->GetPointData()) return {};
    vtkPointData* pd = ds->GetPointData();
    for (const QString& n : {QStringLiteral("temperature"), QStringLiteral("T_avg"), QStringLiteral("T")}) {
        if (vtkDataArray* a = findArrayCaseInsensitive(pd, n)) {
            return QString::fromUtf8(a->GetName());
        }
    }
    return {};
}

bool FieldFunctionEngine::validateExpression(const QString& expression,
                                             QString& error,
                                             const QStringList& extraKnownFields) {
    const QString trimmed = expression.trimmed();
    if (trimmed.isEmpty()) {
        error = QStringLiteral("Expression cannot be empty.");
        return false;
    }
    CompiledExpression compiled;
    ExprParser parser(trimmed.toStdString(), nullptr, extraKnownFields);
    return parser.parse(compiled, error);
}

vtkSmartPointer<vtkDataSet> FieldFunctionEngine::evaluateExpression(vtkDataSet* input,
                                                                    const QString& expression,
                                                                    const QString& outputName,
                                                                    const coollbm::generic::CoolLBMDeck& deck,
                                                                    QString& error) {
    if (!input || !input->GetPointData()) {
        error = QStringLiteral("No flow-field dataset is loaded.");
        return nullptr;
    }
    const QString trimmed = expression.trimmed();
    if (trimmed.isEmpty()) {
        error = QStringLiteral("Field function expression is empty.");
        return nullptr;
    }

    vtkSmartPointer<vtkDataSet> work = shallowClone(input);
    CompiledExpression compiled;
    ExprParser parser(trimmed.toStdString(), work->GetPointData());
    if (!parser.parse(compiled, error)) {
        return nullptr;
    }

    if (compiled.needVorticity || compiled.needQCriterion || compiled.needStrain || compiled.needLambda2) {
        ensureGradientFields(work,
                             compiled.needVorticity,
                             compiled.needQCriterion,
                             false,
                             compiled.needStrain || compiled.needLambda2);
        if (compiled.needStrain || compiled.needLambda2) {
            computeStrainAndLambda2(work, compiled.needStrain, compiled.needLambda2);
        }
    }

    const FieldReferenceParams ref = referenceParams(deck);
    vtkPointData* pd = work->GetPointData();
    vtkDataArray* velArr = findArrayCaseInsensitive(pd, findVelocityArrayName(work));
    vtkDataArray* rhoArr = findArrayCaseInsensitive(pd, findDensityArrayName(work));
    vtkDataArray* tempArr = findArrayCaseInsensitive(pd, findTemperatureArrayName(work));
    vtkDataArray* vortArr = compiled.needVorticity ? findArrayCaseInsensitive(pd, QStringLiteral("Vorticity")) : nullptr;
    vtkDataArray* qArr = compiled.needQCriterion ? findArrayCaseInsensitive(pd, QStringLiteral("Q-Criterion")) : nullptr;
    vtkDataArray* strainArr = compiled.needStrain ? findArrayCaseInsensitive(pd, QStringLiteral("Strain Rate")) : nullptr;
    vtkDataArray* lam2Arr = compiled.needLambda2 ? findArrayCaseInsensitive(pd, QStringLiteral("Lambda2")) : nullptr;

    std::vector<vtkDataArray*> extraArrs;
    extraArrs.reserve(compiled.extraArrayNames.size());
    for (const QString& nm : compiled.extraArrayNames) {
        extraArrs.push_back(findArrayCaseInsensitive(pd, nm));
    }

    const vtkIdType nPts = work->GetNumberOfPoints();
    auto outArr = vtkSmartPointer<vtkFloatArray>::New();
    const QString arrName = outputName.trimmed().isEmpty() ? QStringLiteral("Custom Field") : outputName.trimmed();
    outArr->SetName(arrName.toUtf8().constData());
    outArr->SetNumberOfComponents(1);
    outArr->SetNumberOfTuples(nPts);

    ExprEvalContext ctx;
    ctx.uRef = ref.uRef;
    ctx.rhoRef = ref.rhoRef;
    ctx.cs = ref.cs;
    ctx.qInf = ref.qInf;
    ctx.extraArrayValues.resize(extraArrs.size(), 0.0);

    const double invQInf = 1.0 / std::max(1.0e-12, ref.qInf);
    const double invCs = 1.0 / std::max(1.0e-12, ref.cs);
    double pt[3] = {0.0, 0.0, 0.0};
    double v[3] = {0.0, 0.0, 0.0};
    double w[3] = {0.0, 0.0, 0.0};

    for (vtkIdType i = 0; i < nPts; ++i) {
        work->GetPoint(i, pt);
        ctx.x = pt[0];
        ctx.y = pt[1];
        ctx.z = pt[2];

        if (velArr) {
            velArr->GetTuple(i, v);
            ctx.ux = v[0];
            ctx.uy = v[1];
            ctx.uz = v[2];
            ctx.uMag = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }
        ctx.rho = rhoArr ? rhoArr->GetComponent(i, 0) : ref.rhoRef;
        ctx.p = ref.cs2 * (ctx.rho - ref.rhoRef);
        ctx.cp = ctx.p * invQInf;
        ctx.pTotal = ctx.p + 0.5 * ctx.rho * ctx.uMag * ctx.uMag;
        ctx.mach = ctx.uMag * invCs;
        ctx.temp = tempArr ? tempArr->GetComponent(i, 0) : 0.0;

        if (vortArr) {
            vortArr->GetTuple(i, w);
            ctx.vortX = w[0];
            ctx.vortY = w[1];
            ctx.vortZ = w[2];
            ctx.vortMag = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        }
        ctx.qCrit = qArr ? qArr->GetComponent(i, 0) : 0.0;
        ctx.strainRate = strainArr ? strainArr->GetComponent(i, 0) : 0.0;
        ctx.lambda2 = lam2Arr ? lam2Arr->GetComponent(i, 0) : 0.0;

        for (std::size_t k = 0; k < extraArrs.size(); ++k) {
            vtkDataArray* ea = extraArrs[k];
            if (!ea) {
                ctx.extraArrayValues[k] = 0.0;
            } else if (ea->GetNumberOfComponents() == 3) {
                double ev[3] = {0.0, 0.0, 0.0};
                ea->GetTuple(i, ev);
                ctx.extraArrayValues[k] = std::sqrt(ev[0] * ev[0] + ev[1] * ev[1] + ev[2] * ev[2]);
            } else {
                ctx.extraArrayValues[k] = ea->GetComponent(i, 0);
            }
        }

        const double val = compiled.root->eval(ctx);
        outArr->SetValue(i, std::isfinite(val) ? static_cast<float>(val) : 0.0f);
    }

    pd->RemoveArray(arrName.toUtf8().constData());
    pd->AddArray(outArr);
    return work;
}

vtkSmartPointer<vtkDataSet> FieldFunctionEngine::ensureField(vtkDataSet* input,
                                                             const QString& requestedField,
                                                             const coollbm::generic::CoolLBMDeck& deck,
                                                             const QVector<UserFieldFunctionSpec>& userFns,
                                                             vtkDataSet* timeAverageDataset,
                                                             QString* errorOut) {
    if (!input) return nullptr;
    const QString trimmed = requestedField.trimmed();
    if (trimmed.isEmpty()) return input;

    // 1. Check custom user field functions first (re-evaluate if missing)
    for (const auto& uf : userFns) {
        if (uf.name.compare(trimmed, Qt::CaseInsensitive) == 0) {
            if (input->GetPointData() && findArrayCaseInsensitive(input->GetPointData(), uf.name)) {
                return input;
            }
            QString err;
            auto evaluated = evaluateExpression(input, uf.expression, uf.name, deck, err);
            if (!evaluated && errorOut) *errorOut = err;
            return evaluated ? evaluated : vtkSmartPointer<vtkDataSet>(input);
        }
    }

    // 2. Native point or cell array already present
    if (input->GetPointData() && findArrayCaseInsensitive(input->GetPointData(), trimmed)) {
        return input;
    }
    if (input->GetCellData() && input->GetCellData()->GetArray(trimmed.toUtf8().constData())) {
        return input;
    }

    const QString k = trimmed.toLower();
    const FieldReferenceParams ref = referenceParams(deck);

    // 3. Built-in pressure & Mach fields
    if (k == QStringLiteral("static pressure") ||
        k == QStringLiteral("pressure coefficient") ||
        k == QStringLiteral("total pressure") ||
        k == QStringLiteral("local mach")) {
        auto work = shallowClone(input);
        computePressureAndMachFields(work,
                                     ref,
                                     k == QStringLiteral("static pressure"),
                                     k == QStringLiteral("pressure coefficient"),
                                     k == QStringLiteral("total pressure"),
                                     k == QStringLiteral("local mach"));
        return work;
    }

    // 4. Gradient / vortex identification fields
    if (k == QStringLiteral("vorticity") ||
        k == QStringLiteral("q-criterion") ||
        k == QStringLiteral("divergence") ||
        k == QStringLiteral("strain rate") ||
        k == QStringLiteral("lambda2")) {
        vtkSmartPointer<vtkDataSet> work = shallowClone(input);
        const bool needGrad = (k == QStringLiteral("strain rate") || k == QStringLiteral("lambda2"));
        if (!ensureGradientFields(work,
                                  k == QStringLiteral("vorticity"),
                                  k == QStringLiteral("q-criterion"),
                                  k == QStringLiteral("divergence"),
                                  needGrad)) {
            if (errorOut) *errorOut = QStringLiteral("Velocity array required to compute %1.").arg(trimmed);
            return input;
        }
        if (needGrad) {
            computeStrainAndLambda2(work,
                                    k == QStringLiteral("strain rate"),
                                    k == QStringLiteral("lambda2"));
        }
        return work;
    }

    // 5. Instantaneous velocity fluctuation u' = u - u_avg
    if (k == QStringLiteral("velocity fluctuation")) {
        if (!timeAverageDataset) {
            if (errorOut) {
                *errorOut = QStringLiteral("Velocity Fluctuation requires a time-averaged field (_avg_*.vtk) in the active results.");
            }
            return input;
        }
        QString diffErr;
        auto diff = computeDifferenceDataset(input, timeAverageDataset, deck, diffErr);
        if (!diff) {
            if (errorOut) *errorOut = diffErr;
            return input;
        }
        if (vtkDataArray* dv = findArrayCaseInsensitive(diff->GetPointData(), QStringLiteral("delta_velocity"))) {
            vtkSmartPointer<vtkFloatArray> fluc = vtkSmartPointer<vtkFloatArray>::New();
            fluc->DeepCopy(dv);
            fluc->SetName("Velocity Fluctuation");
            auto work = shallowClone(input);
            work->GetPointData()->AddArray(fluc);
            return work;
        }
    }

    return input;
}

vtkSmartPointer<vtkDataSet> FieldFunctionEngine::computeDifferenceDataset(vtkDataSet* datasetA,
                                                                          vtkDataSet* datasetB,
                                                                          const coollbm::generic::CoolLBMDeck& deck,
                                                                          QString& error) {
    if (!datasetA || !datasetB) {
        error = QStringLiteral("Both datasets A and B must be valid to compute a difference field.");
        return nullptr;
    }
    vtkSmartPointer<vtkDataSet> alignedB = datasetB;
    bool sameTopology = (datasetA->GetNumberOfPoints() == datasetB->GetNumberOfPoints());
    if (sameTopology) {
        auto* imgA = vtkImageData::SafeDownCast(datasetA);
        auto* imgB = vtkImageData::SafeDownCast(datasetB);
        if (imgA && imgB) {
            int dA[3] = {0}, dB[3] = {0};
            double oA[3] = {0}, oB[3] = {0}, sA[3] = {0}, sB[3] = {0};
            imgA->GetDimensions(dA);
            imgB->GetDimensions(dB);
            imgA->GetOrigin(oA);
            imgB->GetOrigin(oB);
            imgA->GetSpacing(sA);
            imgB->GetSpacing(sB);
            for (int a = 0; a < 3; ++a) {
                const double tolS = 1.0e-5 * std::max(1.0, std::fabs(sA[a]));
                const double tolO = 1.0e-5 * std::max(1.0, std::fabs(oA[a]) + std::fabs(sA[a]));
                if (dA[a] != dB[a] || std::fabs(sA[a] - sB[a]) > tolS || std::fabs(oA[a] - oB[a]) > tolO) {
                    sameTopology = false;
                    break;
                }
            }
        } else if (datasetA->GetNumberOfPoints() > 0) {
            double pA[3] = {0.0}, pB[3] = {0.0};
            datasetA->GetPoint(0, pA);
            datasetB->GetPoint(0, pB);
            const double d0 = std::fabs(pA[0] - pB[0]) + std::fabs(pA[1] - pB[1]) + std::fabs(pA[2] - pB[2]);
            datasetA->GetPoint(datasetA->GetNumberOfPoints() - 1, pA);
            datasetB->GetPoint(datasetB->GetNumberOfPoints() - 1, pB);
            const double d1 = std::fabs(pA[0] - pB[0]) + std::fabs(pA[1] - pB[1]) + std::fabs(pA[2] - pB[2]);
            if (d0 > 1.0e-5 || d1 > 1.0e-5) sameTopology = false;
        }
    }

    vtkDataArray* validMask = nullptr;
    if (!sameTopology) {
        vtkNew<vtkProbeFilter> probe;
        probe->SetInputData(datasetA);
        probe->SetSourceData(datasetB);
        probe->Update();
        alignedB = vtkDataSet::SafeDownCast(probe->GetOutput());
        if (!alignedB) {
            error = QStringLiteral("Failed to interpolate dataset B onto dataset A grid.");
            return nullptr;
        }
        if (alignedB->GetPointData()) {
            validMask = alignedB->GetPointData()->GetArray("vtkValidPointMask");
        }
    }

    vtkSmartPointer<vtkDataSet> out = shallowClone(datasetA);
    vtkPointData* pdA = datasetA->GetPointData();
    vtkPointData* pdB = alignedB->GetPointData();
    vtkPointData* pdOut = out->GetPointData();
    if (!pdA || !pdB || !pdOut) {
        error = QStringLiteral("Input datasets are missing point-data fields.");
        return nullptr;
    }

    const vtkIdType nPts = datasetA->GetNumberOfPoints();
    const FieldReferenceParams ref = referenceParams(deck);
    bool anyDiffArray = false;

    // Velocity difference
    vtkDataArray* velA = findArrayCaseInsensitive(pdA, findVelocityArrayName(datasetA));
    vtkDataArray* velB = findArrayCaseInsensitive(pdB, findVelocityArrayName(alignedB));
    if (velA && velB && velA->GetNumberOfComponents() >= 3 && velB->GetNumberOfComponents() >= 3) {
        auto dVel = vtkSmartPointer<vtkFloatArray>::New();
        dVel->SetName("delta_velocity");
        dVel->SetNumberOfComponents(3);
        dVel->SetNumberOfTuples(nPts);

        auto dSpeed = vtkSmartPointer<vtkFloatArray>::New();
        dSpeed->SetName("delta_speed");
        dSpeed->SetNumberOfComponents(1);
        dSpeed->SetNumberOfTuples(nPts);

        double a[3] = {0.0}, b[3] = {0.0};
        for (vtkIdType i = 0; i < nPts; ++i) {
            if (validMask && validMask->GetComponent(i, 0) < 0.5) {
                dVel->SetTuple3(i, 0.0, 0.0, 0.0);
                dSpeed->SetValue(i, 0.0f);
                continue;
            }
            velA->GetTuple(i, a);
            velB->GetTuple(i, b);
            const double dx = a[0] - b[0];
            const double dy = a[1] - b[1];
            const double dz = a[2] - b[2];
            dVel->SetTuple3(i, dx, dy, dz);
            const double mA = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            const double mB = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            dSpeed->SetValue(i, static_cast<float>(mA - mB));
        }
        pdOut->AddArray(dVel);
        pdOut->AddArray(dSpeed);
        anyDiffArray = true;
    }

    // Density & Static Pressure difference
    vtkDataArray* rhoA = findArrayCaseInsensitive(pdA, findDensityArrayName(datasetA));
    vtkDataArray* rhoB = findArrayCaseInsensitive(pdB, findDensityArrayName(alignedB));
    if (rhoA && rhoB) {
        auto dRho = vtkSmartPointer<vtkFloatArray>::New();
        dRho->SetName("delta_rho");
        dRho->SetNumberOfTuples(nPts);

        auto dP = vtkSmartPointer<vtkFloatArray>::New();
        dP->SetName("delta_pressure");
        dP->SetNumberOfTuples(nPts);

        for (vtkIdType i = 0; i < nPts; ++i) {
            if (validMask && validMask->GetComponent(i, 0) < 0.5) {
                dRho->SetValue(i, 0.0f);
                dP->SetValue(i, 0.0f);
                continue;
            }
            const double dr = rhoA->GetComponent(i, 0) - rhoB->GetComponent(i, 0);
            dRho->SetValue(i, static_cast<float>(dr));
            dP->SetValue(i, static_cast<float>(ref.cs2 * dr));
        }
        pdOut->AddArray(dRho);
        pdOut->AddArray(dP);
        anyDiffArray = true;
    }

    // Temperature difference (if present in both)
    vtkDataArray* tA = findArrayCaseInsensitive(pdA, findTemperatureArrayName(datasetA));
    vtkDataArray* tB = findArrayCaseInsensitive(pdB, findTemperatureArrayName(alignedB));
    if (tA && tB) {
        auto dT = vtkSmartPointer<vtkFloatArray>::New();
        dT->SetName("delta_temperature");
        dT->SetNumberOfTuples(nPts);
        for (vtkIdType i = 0; i < nPts; ++i) {
            if (validMask && validMask->GetComponent(i, 0) < 0.5) {
                dT->SetValue(i, 0.0f);
                continue;
            }
            dT->SetValue(i, static_cast<float>(tA->GetComponent(i, 0) - tB->GetComponent(i, 0)));
        }
        pdOut->AddArray(dT);
        anyDiffArray = true;
    }

    if (!anyDiffArray) {
        error = QStringLiteral("Datasets A and B share no comparable fields (velocity, density, or temperature).");
        return nullptr;
    }
    return out;
}

} // namespace coollbm::gui

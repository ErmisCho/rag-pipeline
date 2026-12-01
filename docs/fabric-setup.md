# Fabric setup (owner steps, researched 2026-12-01)

Fabric trials need a work account (Entra ID). A personal Gmail/Outlook address can't start one directly.
The Microsoft 365 Developer sandbox is not available to individuals (needs Visual Studio subscription or partner status).

## Steps

1. **Azure free account**: azure.microsoft.com, "Try Azure for free", sign up with your personal email.
   $0, $200 credit for 30 days. Asks for phone verification and a non-prepaid card; no charge unless you upgrade.
2. **Work user**: Azure portal, Microsoft Entra ID, Users, New user, Create new user.
   Note the sign-in name (`name@<tenant>.onmicrosoft.com`) and password. Free.
3. **Fabric**: sign in at app.fabric.microsoft.com with that user, set up MFA when asked.
4. **Trial**: profile icon (top right), Free trial, pick a region (West Europe), Activate.
   60 days, F4 or F64 capacity, 1 TB OneLake, no card.
5. **Gateway** (day 5): install the on-premises data gateway (version 3000.214.2+) on this PC, sign in with the
   work user. Needs outbound access to `*.frontend.clouddatahub.net`.
6. **Key Vault** (day 5): create one in the Azure free subscription; give your work user Get on secrets.
   Notebooks read secrets with `notebookutils.credentials.getSecret('https://<name>.vault.azure.net/', '<secret>')`.

## Known risks

- New tenants can be refused a trial or limited to F4. Fallback: a paid F2 capacity, paused when not in use.
- No doc states that gateways work on a trial; nothing lists them as excluded either. Untested.
- Environments take `.whl` and `.jar`; jars need "Full" publish mode. Runtime 2.0 = Spark 4.1, Scala 2.13,
  Java 21, Python 3.13 (matches the local image).
- Power BI Direct Lake works on Lakehouse Delta tables with the trial (not in "My workspace").

Sources: learn.microsoft.com/fabric/fundamentals/free-trial-account-personal-email, .../fabric-trial,
.../data-factory/how-to-access-on-premises-data, .../data-engineering/environment-manage-library,
.../notebookutils/notebookutils-credentials, .../fundamentals/direct-lake-overview

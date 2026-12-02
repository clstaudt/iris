// A contributor's pull request that has waited on its author for a week (a
// review asked for changes, or a check fails) with no comment or commit from
// them since is marked stale, and closed two weeks after it was marked. A
// comment or a commit of the author's takes the mark away, and so does
// nothing waiting on them any more. Drafts are left alone, and so are the
// pull requests of the repository's owner, members and collaborators. GitHub
// cannot delete a pull request: closing it is as far as this goes.
//
// After tuttle-dev/tuttle's PR stale check. Run once a day by
// .github/workflows/pr-stale-check.yml, through actions/github-script, which
// hands it the API client, the event's context and the logger.

const STALE_LABEL = "stale";
const STALE_AFTER_DAYS = 7;
const CLOSE_AFTER_DAYS = 14;
const MAINTAINERS = ["OWNER", "MEMBER", "COLLABORATOR"];
const DAY = 86_400_000;

module.exports = async ({ github, context, core, now = Date.now() }) => {
  const repo = { owner: context.repo.owner, repo: context.repo.repo };
  await github.rest.issues.getLabel({ ...repo, name: STALE_LABEL }).catch(() =>
    github.rest.issues.createLabel({
      ...repo,
      name: STALE_LABEL,
      color: "ededed",
      description: "Waited on its author for a week; closes two weeks later",
    }),
  );

  const pulls = await github.paginate(github.rest.pulls.list, { ...repo, state: "open", per_page: 100 });
  for (const pr of pulls) {
    if (pr.draft || MAINTAINERS.includes(pr.author_association)) continue;
    const issue = { ...repo, issue_number: pr.number };
    const marked = pr.labels.some((label) => label.name === STALE_LABEL);
    const unmark = async (why) => {
      if (!marked) return;
      await github.rest.issues.removeLabel({ ...issue, name: STALE_LABEL }).catch(() => {});
      core.info(`#${pr.number}: ${why}, no longer stale`);
    };

    // Since when it has waited on its author: the latest review that asked
    // for changes, or the latest check that failed on its last commit
    let since = null;
    let reason = null;
    const reviews = await github.paginate(github.rest.pulls.listReviews, { ...repo, pull_number: pr.number, per_page: 100 });
    for (const review of reviews) {
      const at = Date.parse(review.submitted_at);
      if (review.state === "CHANGES_REQUESTED" && at > (since ?? 0)) [since, reason] = [at, "changes were asked for"];
    }
    const checks = await github.paginate(github.rest.checks.listForRef, { ...repo, ref: pr.head.sha, per_page: 100 });
    for (const check of checks) {
      const at = Date.parse(check.completed_at);
      if (check.conclusion === "failure" && at > (since ?? 0)) [since, reason] = [at, `the ${check.name} check fails`];
    }
    if (since === null) {
      await unmark("nothing waits on its author");
      continue;
    }

    // A comment or a commit of the author's since then
    const author = pr.user.login;
    const comments = await github.paginate(github.rest.issues.listComments, { ...issue, per_page: 100 });
    const commits = await github.paginate(github.rest.pulls.listCommits, { ...repo, pull_number: pr.number, per_page: 100 });
    const answered =
      comments.some((comment) => comment.user?.login === author && Date.parse(comment.created_at) > since) ||
      commits.some((commit) => commit.author?.login === author && Date.parse(commit.commit.committer.date) > since);
    if (answered) {
      await unmark("its author answered");
      continue;
    }

    const days = Math.floor((now - since) / DAY);
    if (!marked) {
      if (days < STALE_AFTER_DAYS) continue;
      await github.rest.issues.addLabels({ ...issue, labels: [STALE_LABEL] });
      await github.rest.issues.createComment({
        ...issue,
        body:
          `This pull request has waited on its author for ${days} days: ${reason}, with no comment or commit since. ` +
          `It is marked stale, and closes in ${CLOSE_AFTER_DAYS} days unless a comment or a commit comes first.`,
      });
      core.info(`#${pr.number}: marked stale, ${days} days since ${reason}`);
      continue;
    }

    // Marked: closed two weeks after the mark
    const events = await github.paginate(github.rest.issues.listEvents, { ...issue, per_page: 100 });
    const markedAt = events
      .filter((event) => event.event === "labeled" && event.label?.name === STALE_LABEL)
      .map((event) => Date.parse(event.created_at))
      .reduce((latest, at) => Math.max(latest, at), 0);
    if (markedAt && now - markedAt >= CLOSE_AFTER_DAYS * DAY) {
      await github.rest.issues.createComment({
        ...issue,
        body:
          `Closed: marked stale ${CLOSE_AFTER_DAYS} days ago, with no comment or commit since. ` +
          "To carry on, reopen it or open a new one.",
      });
      await github.rest.pulls.update({ ...repo, pull_number: pr.number, state: "closed" });
      core.info(`#${pr.number}: closed, stale for ${CLOSE_AFTER_DAYS} days`);
    }
  }
};

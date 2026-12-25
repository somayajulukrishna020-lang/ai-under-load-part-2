// Made by "python -m refund_lab make-google-form". Paste it into https://script.new and press Run.
// It finds the photos in your Google Drive, makes the form and prints the link for your friends.
// It holds only what a labeller may see. No planned answer is in this file.
const STUDY = __STUDY__;

function makeForm() {
  const photos = findPhotos();  // Stops here if any photo is missing, before a form is made.
  const form = FormApp.create(STUDY.title, true);
  try {
    form.setDescription(STUDY.instructions).setProgressBar(true).setCollectEmail(false);
    form.setConfirmationMessage("Thank you! You're done. Please don't discuss the photos yet.");
    addChoice(form, STUDY.letterQuestion, STUDY.letters);
    STUDY.cases.forEach((c, i) => {
      const photo = photos[c.photo];
      // Lets a friend zoom in, because a form shrinks its pictures.
      photo.setSharing(DriveApp.Access.ANYONE_WITH_LINK, DriveApp.Permission.VIEW);
      form.addPageBreakItem()
        .setTitle(`Photo ${i + 1} of ${STUDY.cases.length}`)
        .setHelpText(`CLAIM: ${c.claim}\n\nORDER: ${c.order}\n\nPOLICY: ${c.policy}\n\n` +
                     `Open the photo at full size: ${photo.getUrl()}`);
      form.addImageItem().setTitle(c.id).setImage(photo.getBlob()).setWidth(740);
      addChoice(form, c.decisionQuestion, STUDY.decisions);
      addChoice(form, c.surenessQuestion, STUDY.sureness);
    });
  } catch (error) {
    DriveApp.getFileById(form.getId()).setTrashed(true);  // Don't leave half a form behind.
    throw error;
  }
  console.log("LINK FOR YOUR FRIENDS: " + form.getPublishedUrl());
  console.log("YOUR OWN LINK, to see the answers: " + form.getEditUrl());
}

function addChoice(form, question, choices) {
  form.addMultipleChoiceItem().setTitle(question).setChoiceValues(choices).setRequired(true);
}

function findPhotos() {
  const folders = DriveApp.getFoldersByName(STUDY.folder);
  if (!folders.hasNext()) throw new Error(`No folder called ${STUDY.folder} in your Drive`);
  const folder = folders.next();
  if (folders.hasNext()) throw new Error(`Two folders are called ${STUDY.folder}. Keep only one`);
  const found = {}, missing = [];
  STUDY.cases.forEach(c => {
    const files = folder.getFilesByName(c.photo);
    if (files.hasNext()) found[c.photo] = files.next(); else missing.push(c.photo);
    if (files.hasNext()) throw new Error(`${c.photo} is in the folder twice. Keep only one`);
  });
  if (missing.length) throw new Error("Photos missing from the folder: " + missing.join(", "));
  return found;
}
